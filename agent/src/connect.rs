//! Connectors: wire a local coding tool to the OpenHydra gateway by merging an OpenHydra block into
//! the tool's own config file. Shared by the `openhydra connect` CLI subcommand and the desktop
//! "Connect" button — one implementation, so a fix (e.g. Continue's required `name`/`version`)
//! lands in both.
//!
//! Design (grounded in live validation, 2026-08-14 / 2026-08-18):
//!   • OpenCode  → ~/.config/opencode/opencode.json — a custom `@ai-sdk/openai-compatible` provider.
//!   • Claude Code → ~/.claude/settings.json — an `env` block (ANTHROPIC_BASE_URL/KEY).
//!   • Continue  → ~/.continue/config.yaml — an entry in `models:` (+ required top-level name/version).
//!   • Hermes    → ~/.hermes/config.yaml — the active `model:` block (provider=custom, id field `name`).
//!   • Pi        → ~/.pi/agent/models.json — a `providers.openhydra` entry.
//!   • Codex     → ~/.codex/config.toml (or `$CODEX_HOME`) — a `[model_providers.openhydra]` table
//!     (Responses wire API) and the top-level `model_provider` / `model`.
//!
//! Every writer is a PURE merge (unit-tested below): parse the existing file, insert/replace ONLY the
//! OpenHydra-owned key (idempotent, never clobbers unrelated config), re-serialize. [`apply`] backs the
//! file up first and reports exactly what changed.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{json, Value};

use crate::gateway_key;
/// The meta-model every connector defaults to (the gateway resolves it to a live model). Used where
/// a FULLY-QUALIFIED reference is expected (Hermes' `name`, Continue's `model`, OpenCode's top-level
/// `provider/model`).
const AUTO_MODEL: &str = "openhydra/auto";
/// The bare meta-model id used INSIDE a provider block (OpenCode's `models` key, Pi's `id`). Tools
/// that split `--model provider/model` on `/` would parse `openhydra/auto` as provider=`openhydra`,
/// model=`auto` and then fail to find a declared model called `openhydra/auto` — silently falling
/// back to their default (OpenCode → kimi, Pi → "custom model id" warning). The gateway accepts a
/// bare `auto` (see `is_auto_model`), so the id declared under the `openhydra` provider must be `auto`.
const AUTO_ID: &str = "auto";

/// How a connector is wired (which config file + shape).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    OpencodeJson,
    ClaudeSettings,
    ContinueYaml,
    HermesYaml,
    PiModelsJson,
    CodexToml,
}

/// Where a tool can run, so the UI can offer a per-surface switcher (Terminal ↔ App/Editor) and pick
/// the right "run" action. A tool's surfaces share ONE config file — switching surface changes only
/// the snippet + run button, never what Connect writes. See `docs/CONNECT_AND_RUN_PLAN.md`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Surface {
    /// A CLI/TUI run in a terminal — "run" = copy `openhydra launch <tool>`.
    Terminal,
    /// A code-editor extension (VS Code / JetBrains) — "run" = open the editor.
    Editor,
    /// A standalone desktop GUI app — "run" = open the app.
    App,
}

impl Surface {
    /// Lowercase tag used on the wire / in the UI dataset.
    pub fn as_str(self) -> &'static str {
        match self {
            Surface::Terminal => "terminal",
            Surface::Editor => "editor",
            Surface::App => "app",
        }
    }
}

pub struct ToolSpec {
    pub key: &'static str,
    pub label: &'static str,
    /// Candidate binary names for PATH detection; empty ⇒ detect by config dir instead.
    pub bins: &'static [&'static str],
    pub kind: Kind,
    /// Surfaces this tool runs on; the first is the default-selected one in the UI switcher.
    pub surfaces: &'static [Surface],
    /// Whether declaring specific network models in this tool's own picker is meaningful (drives the
    /// GUI model selector). opencode/pi/continue list several; claude/codex take one (see
    /// `single_model`); hermes is single-endpoint.
    pub declares_models: bool,
    /// The tool is set to one model at a time (Claude Code's `model`, Codex's `model`): the first
    /// declared model is the one used; a later choice replaces it.
    pub single_model: bool,
    /// macOS `.app` name for `open -a` when the active surface is App/Editor. `None` ⇒ no GUI to open
    /// (Terminal-only tools). PROVISIONAL — confirm against the installed app in the live test.
    pub gui_target: Option<&'static str>,
}

pub const TOOLS: &[ToolSpec] = &[
    // OpenCode — `opencode` CLI/TUI *and* the `ai.opencode.desktop` app; both read ~/.config/opencode.
    ToolSpec { key: "opencode", label: "OpenCode", bins: &["opencode"], kind: Kind::OpencodeJson,
               surfaces: &[Surface::Terminal, Surface::App], declares_models: true, single_model: false, gui_target: Some("OpenCode") },
    // Claude Code — `claude` CLI *and* the VS Code/JetBrains extension; both read ~/.claude/settings.json.
    ToolSpec { key: "claude", label: "Claude Code", bins: &["claude"], kind: Kind::ClaudeSettings,
               surfaces: &[Surface::Terminal, Surface::Editor], declares_models: true, single_model: true, gui_target: Some("Visual Studio Code") },
    // Continue is a VS Code / JetBrains extension (no CLI) — detected by its config dir.
    ToolSpec { key: "continue", label: "Continue", bins: &[], kind: Kind::ContinueYaml,
               surfaces: &[Surface::Editor], declares_models: true, single_model: false, gui_target: Some("Visual Studio Code") },
    // Hermes Agent (Nous Research) — YAML config, OpenAI-compatible custom provider; CLI *and* app.
    ToolSpec { key: "hermes", label: "Hermes", bins: &["hermes", "hermes-agent"], kind: Kind::HermesYaml,
               surfaces: &[Surface::Terminal, Surface::App], declares_models: false, single_model: false, gui_target: Some("Hermes") },
    // Pi (earendil-works) — static models.json, OpenAI-compatible provider. `pi` risks a PATH
    // collision, but the config dir (~/.pi/agent) is the real evidence; bins gives a fast path.
    ToolSpec { key: "pi", label: "Pi", bins: &["pi"], kind: Kind::PiModelsJson,
               surfaces: &[Surface::Terminal], declares_models: true, single_model: false, gui_target: None },
    // Codex (OpenAI) — the `codex` CLI; its IDE extension and app read the same config.toml. Speaks
    // only the Responses API, which the gateway serves at `/v1/responses`.
    ToolSpec { key: "codex", label: "Codex", bins: &["codex"], kind: Kind::CodexToml,
               surfaces: &[Surface::Terminal], declares_models: true, single_model: true, gui_target: None },
];

pub fn spec(key: &str) -> Option<&'static ToolSpec> {
    TOOLS.iter().find(|t| t.key == key)
}

impl ToolSpec {
    /// True if the tool has a Terminal surface (its "run" can copy `openhydra launch <key>`).
    pub fn has_terminal(&self) -> bool {
        self.surfaces.contains(&Surface::Terminal)
    }
    /// True if the tool has a GUI surface to open (App or Editor) and a target to open it with.
    pub fn has_gui(&self) -> bool {
        self.gui_target.is_some()
    }
    /// The verb natural to this tool, shown on its card + in its Terminal snippet: `launch` for
    /// tools we can run (terminal CLIs), `connect` for run-less tools (editor extensions).
    pub fn natural_verb(&self) -> &'static str {
        if self.has_terminal() {
            "launch"
        } else {
            "connect"
        }
    }
}

/// How to install a tool, for `openhydra launch` and the app's Connect screen: its install command,
/// or "see <its site>". Empty for a tool with no install to suggest (Continue is an editor extension,
/// installed from the editor).
pub fn install_hint(key: &str) -> &'static str {
    match key {
        "claude" => "npm install -g @anthropic-ai/claude-code",
        "opencode" => "see https://opencode.ai",
        "hermes" => "see https://hermes-agent.nousresearch.com",
        "pi" => "curl -fsSL https://pi.dev/install.sh | sh",
        "codex" => "npm install -g @openai/codex",
        _ => "",
    }
}

/// `$HOME` (unix) / `%USERPROFILE%` (windows).
fn home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

/// The config file a tool's OpenHydra block lives in.
pub fn config_path(kind: Kind) -> Option<PathBuf> {
    let h = home()?;
    Some(match kind {
        // OpenCode honours $XDG_CONFIG_HOME; fall back to ~/.config.
        Kind::OpencodeJson => xdg_config().unwrap_or_else(|| h.join(".config")).join("opencode/opencode.json"),
        Kind::ClaudeSettings => h.join(".claude/settings.json"),
        Kind::ContinueYaml => h.join(".continue/config.yaml"),
        Kind::HermesYaml => h.join(".hermes/config.yaml"),
        Kind::PiModelsJson => h.join(".pi/agent/models.json"),
        // Codex honours $CODEX_HOME (default ~/.codex).
        Kind::CodexToml => std::env::var_os("CODEX_HOME")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| h.join(".codex"))
            .join("config.toml"),
    })
}

/// A tool's config path relative to a Linux home (its default, without `$XDG_CONFIG_HOME` or
/// `$CODEX_HOME`): where it lives inside a WSL distro.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn home_relative(kind: Kind) -> &'static str {
    match kind {
        Kind::OpencodeJson => ".config/opencode/opencode.json",
        Kind::ClaudeSettings => ".claude/settings.json",
        Kind::ContinueYaml => ".continue/config.yaml",
        Kind::HermesYaml => ".hermes/config.yaml",
        Kind::PiModelsJson => ".pi/agent/models.json",
        Kind::CodexToml => ".codex/config.toml",
    }
}

fn xdg_config() -> Option<PathBuf> {
    std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).filter(|p| !p.as_os_str().is_empty())
}

pub fn kind_str(k: Kind) -> &'static str {
    match k {
        Kind::OpencodeJson => "opencode",
        Kind::ClaudeSettings => "claude",
        Kind::ContinueYaml => "continue",
        Kind::HermesYaml => "hermes",
        Kind::PiModelsJson => "pi",
        Kind::CodexToml => "codex",
    }
}

/// Resolve a tool binary to a runnable path — PATH first (a shell-launched CLI has it), then
/// common install dirs + node/pipx/bun user bins (covers a minimal env, same rationale as the
/// desktop engine resolver).
pub fn resolve_tool_bin(bins: &[&str]) -> Option<PathBuf> {
    let probe = if cfg!(windows) { "where" } else { "which" };
    for b in bins {
        // Capture the *full resolved path* (with extension on Windows, e.g. `…\claude.cmd`) — a bare
        // name won't run on Windows, and the full path is what `exec_tool` needs to detect a shim.
        let mut cmd = crate::proc::command(probe);
        cmd.arg(b).stderr(std::process::Stdio::null());
        if let Ok(out) = cmd.output() {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
                // On Windows `where` may list an extensionless bash shim before the runnable
                // `.cmd`/`.exe`; prefer a directly-runnable extension. Elsewhere the one `which`
                // line is the answer.
                let picked = if cfg!(windows) {
                    lines
                        .iter()
                        .find(|l| {
                            let low = l.to_ascii_lowercase();
                            low.ends_with(".exe") || low.ends_with(".cmd") || low.ends_with(".bat")
                        })
                        .or_else(|| lines.first())
                        .copied()
                } else {
                    lines.first().copied()
                };
                if let Some(p) = picked {
                    return Some(PathBuf::from(p));
                }
            }
        }
        #[cfg(not(windows))]
        {
            for dir in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"] {
                let c = Path::new(dir).join(b);
                if c.exists() {
                    return Some(c);
                }
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            // `.opencode/bin` = OpenCode's official installer; `.local/bin` = npm-user / curl
            // installers (pi, hermes); `.bun/bin`, `.npm-global/bin` = other JS toolchains.
            for rel in [".opencode/bin", ".npm-global/bin", ".local/bin", ".bun/bin"] {
                let c = Path::new(&home).join(rel).join(b);
                if c.exists() {
                    return Some(c);
                }
            }
        }
    }
    None
}

// ── Pure config merges (unit-tested) ─────────────────────────────────────────

/// The base URL a tool should call. OpenCode/Continue/Hermes/Pi speak OpenAI (`/v1`); Claude Code
/// speaks the Anthropic Messages API and appends `/v1/messages` itself, so it takes the bare origin.
fn base_for(kind: Kind, origin: &str) -> String {
    match kind {
        Kind::OpencodeJson | Kind::ContinueYaml | Kind::HermesYaml | Kind::PiModelsJson | Kind::CodexToml => format!("{origin}/v1"),
        Kind::ClaudeSettings => origin.to_string(),
    }
}

/// Merge the `openhydra` provider into OpenCode's JSON config. Idempotent; only touches
/// `provider.openhydra`, `$schema`, and (when absent) the default `model`.
pub fn merge_opencode_json(existing: &str, api_base: &str, extra_models: &[String], api_key: &str) -> Result<(String, &'static str), String> {
    let mut root: Value = parse_json_or_empty(existing, "opencode.json")?;
    let obj = root.as_object_mut().ok_or("opencode.json is not a JSON object")?;
    obj.entry("$schema").or_insert_with(|| json!("https://opencode.ai/config.json"));
    let had = obj.get("provider").and_then(|p| p.get("openhydra")).is_some();
    // Bare `auto` id (NOT `openhydra/auto`) — OpenCode splits `provider/model` on `/`. Plus each
    // user-chosen model, so it shows in OpenCode's model picker as `openhydra/<id>`.
    let mut models_map = serde_json::Map::new();
    models_map.insert(AUTO_ID.into(), json!({ "name": "OpenHydra Auto" }));
    for m in extra_models {
        models_map.insert(m.clone(), json!({ "name": m }));
    }
    let provider = obj.entry("provider").or_insert_with(|| json!({}));
    let provider = provider.as_object_mut().ok_or("`provider` in opencode.json is not an object")?;
    provider.insert(
        "openhydra".into(),
        json!({
            "npm": "@ai-sdk/openai-compatible",
            "name": "OpenHydra",
            "options": { "baseURL": api_base, "apiKey": api_key },
            "models": Value::Object(models_map),
        }),
    );
    // Activate OpenHydra as the default model only if the user hasn't chosen one — never override a
    // REAL selection. But DO migrate our own earlier buggy default (`openhydra/openhydra/auto`, which
    // OpenCode mis-parses to model `openhydra/auto` and then can't find → falls back to its default)
    // to the correct `openhydra/auto` (= provider `openhydra`, model `auto`, the bare id declared above).
    let our_ref = format!("openhydra/{AUTO_ID}");
    let stale_default = format!("openhydra/openhydra/{AUTO_ID}");
    let cur = obj.get("model").and_then(|v| v.as_str());
    if cur.is_none() || cur == Some(stale_default.as_str()) {
        obj.insert("model".into(), json!(our_ref));
    }
    Ok((to_json_pretty(&root)?, if had { "updated" } else { "added" }))
}

/// Merge the OpenHydra endpoint into Claude Code's `settings.json` `env` block. Idempotent; only
/// touches `env.ANTHROPIC_BASE_URL` / `env.ANTHROPIC_API_KEY`, and `env.ANTHROPIC_AUTH_TOKEN` when
/// one is already there: Claude Code sends that token as `Authorization: Bearer` next to the key's
/// `x-api-key`, so a token left from another proxy would reach the gateway in place of ours (checked
/// against Claude Code 2.1.327, 26 Nov). It is set to our key too, and restored on disconnect.
///
/// With a declared `models[0]`, Claude Code uses it: `model` names it (Claude Code sends any id as
/// given; with none it sends its own `claude-*` default, which the gateway routes like `auto`), and
/// `ANTHROPIC_CUSTOM_MODEL_OPTION` keeps it in `/model` after the user switches away. Claude Code's
/// gateway model discovery can't list network models: it keeps only ids containing "claude" or
/// "anthropic".
pub fn merge_claude_settings(existing: &str, origin: &str, api_key: &str, models: &[String]) -> Result<(String, &'static str), String> {
    let mut root: Value = parse_json_or_empty(existing, "settings.json")?;
    let obj = root.as_object_mut().ok_or("settings.json is not a JSON object")?;
    let had = obj.get("env").and_then(|e| e.get("ANTHROPIC_BASE_URL")).is_some();
    let env = obj.entry("env").or_insert_with(|| json!({}));
    let env = env.as_object_mut().ok_or("`env` in settings.json is not an object")?;
    env.insert("ANTHROPIC_BASE_URL".into(), json!(origin));
    env.insert("ANTHROPIC_API_KEY".into(), json!(api_key));
    if env.contains_key("ANTHROPIC_AUTH_TOKEN") {
        env.insert("ANTHROPIC_AUTH_TOKEN".into(), json!(api_key));
    }
    if let Some(m) = models.first() {
        env.insert("ANTHROPIC_CUSTOM_MODEL_OPTION".into(), json!(m));
        env.insert("ANTHROPIC_CUSTOM_MODEL_OPTION_NAME".into(), json!(format!("{m} (OpenHydra)")));
        obj.insert("model".into(), json!(m));
    }
    Ok((to_json_pretty(&root)?, if had { "updated" } else { "added" }))
}

// ── Codex `config.toml` ──────────────────────────────────────────────────────
//
// Edited with `toml_edit`, which keeps the user's comments, layout and key order. (Review 26 Nov:
// the hand-rolled line editor this replaced broke on legal TOML: a byte-order mark or a quoted key
// gave a duplicate key, a provider list written inline made our table illegal, a table name holding
// `#` or `,` was swallowed into ours and deleted, and `[ … ]` inside a multi-line string was taken
// for a table. Each left Codex unable to start, or pointed at its own provider.) A leading
// byte-order mark (PowerShell's UTF-8) and CRLF line ends are kept as found.

/// Our provider's key under `model_providers`.
const CODEX_PROVIDER: &str = "openhydra";

/// A Codex config parsed for editing, and what writing it back must restore.
struct CodexDoc {
    doc: toml_edit::DocumentMut,
    bom: bool,
    crlf: bool,
}

fn codex_doc(content: &str) -> Result<CodexDoc, String> {
    let bom = content.starts_with('\u{feff}');
    let body = content.strip_prefix('\u{feff}').unwrap_or(content);
    let crlf = body.contains("\r\n");
    let doc = body.parse::<toml_edit::DocumentMut>().map_err(|e| format!("parse config.toml: {e}"))?;
    Ok(CodexDoc { doc, bom, crlf })
}

/// A TOML value as JSON, for the saved-values record: strings, numbers and booleans as themselves;
/// anything else as `{"toml": <its TOML text>}`, so it comes back exactly.
fn toml_to_json(v: &toml_edit::Value) -> Value {
    match v {
        toml_edit::Value::String(s) => json!(s.value()),
        toml_edit::Value::Integer(i) => json!(i.value()),
        toml_edit::Value::Float(f) => json!(f.value()),
        toml_edit::Value::Boolean(b) => json!(b.value()),
        other => json!({ "toml": other.to_string().trim() }),
    }
}

fn json_to_toml(v: &Value) -> Result<toml_edit::Value, String> {
    Ok(match v {
        Value::String(s) => toml_edit::Value::from(s.as_str()),
        Value::Bool(b) => toml_edit::Value::from(*b),
        Value::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(i), _) => toml_edit::Value::from(i),
            (None, Some(f)) => toml_edit::Value::from(f),
            _ => return Err(format!("unsupported number {n}")),
        },
        Value::Object(o) if o.get("toml").and_then(Value::as_str).is_some() => o["toml"]
            .as_str()
            .unwrap_or_default()
            .parse::<toml_edit::Value>()
            .map_err(|e| format!("restore a TOML value: {e}"))?,
        other => return Err(format!("unsupported value {other}")),
    })
}

impl CodexDoc {
    fn render(&self) -> String {
        let mut s = self.doc.to_string();
        if self.crlf {
            s = s.replace("\r\n", "\n").replace('\n', "\r\n");
        }
        if self.bom {
            s.insert(0, '\u{feff}');
        }
        s
    }

    /// Whether our provider is defined, however the user's file writes `model_providers`.
    fn has_provider(&self) -> bool {
        self.doc.get("model_providers").and_then(|p| p.as_table_like()).is_some_and(|t| t.contains_key(CODEX_PROVIDER))
    }

    /// Remove our provider (with any sub-tables); whether it was there. A `model_providers` that
    /// only existed to hold it (an implicit table, left empty) goes too.
    fn remove_provider(&mut self) -> bool {
        let Some(item) = self.doc.get_mut("model_providers") else { return false };
        let Some(t) = item.as_table_like_mut() else { return false };
        let had = t.remove(CODEX_PROVIDER).is_some();
        if had && t.is_empty() && item.as_table().is_some_and(|t| t.is_implicit()) {
            self.doc.remove("model_providers");
        }
        had
    }

    /// Define our provider, in whatever form the user's `model_providers` takes. An existing one is
    /// updated in place: settings the user added to it (a timeout, retries) stay (round 2).
    fn set_provider(&mut self, api_base: &str, api_key: &str) -> Result<(), String> {
        let entries = [("name", "OpenHydra"), ("base_url", api_base), ("wire_api", "responses"), ("experimental_bearer_token", api_key)];
        if let Some(ours) = self
            .doc
            .get_mut("model_providers")
            .and_then(|p| p.as_table_like_mut())
            .and_then(|t| t.get_mut(CODEX_PROVIDER))
            .and_then(|o| o.as_table_like_mut())
        {
            for (k, v) in entries {
                match ours.get_mut(k) {
                    Some(item) if item.is_value() => {
                        let mut new = toml_edit::Value::from(v);
                        if let Some(old) = item.as_value() {
                            *new.decor_mut() = old.decor().clone();
                        }
                        *item = toml_edit::Item::Value(new);
                    }
                    _ => {
                        ours.insert(k, toml_edit::value(v));
                    }
                }
            }
            return Ok(());
        }
        match self.doc.get_mut("model_providers") {
            None => {
                let mut table = toml_edit::Table::new();
                for (k, v) in entries {
                    table.insert(k, toml_edit::value(v));
                }
                let mut parent = toml_edit::Table::new();
                parent.set_implicit(true);
                parent.insert(CODEX_PROVIDER, toml_edit::Item::Table(table));
                self.doc.insert("model_providers", toml_edit::Item::Table(parent));
            }
            Some(item) => {
                if let Some(parent) = item.as_table_mut() {
                    let mut table = toml_edit::Table::new();
                    for (k, v) in entries {
                        table.insert(k, toml_edit::value(v));
                    }
                    parent.insert(CODEX_PROVIDER, toml_edit::Item::Table(table));
                } else if let Some(parent) = item.as_inline_table_mut() {
                    let mut table = toml_edit::InlineTable::new();
                    for (k, v) in entries {
                        table.insert(k, toml_edit::Value::from(v));
                    }
                    parent.insert(CODEX_PROVIDER, toml_edit::Value::InlineTable(table));
                } else {
                    return Err("`model_providers` in config.toml is not a table".into());
                }
            }
        }
        Ok(())
    }

    /// A top-level key's value, as JSON (see [`toml_to_json`]).
    fn top(&self, key: &str) -> Option<Value> {
        self.doc.get(key).and_then(|i| i.as_value()).map(toml_to_json)
    }

    /// Set a top-level key (or remove it, `None`), keeping the comment and spacing around the old
    /// value (`model = "gpt-5" # my default` keeps its comment).
    fn set_top(&mut self, key: &str, value: Option<&Value>) -> Result<(), String> {
        match value {
            None => {
                self.doc.remove(key);
            }
            Some(v) => {
                let mut new = json_to_toml(v)?;
                match self.doc.get_mut(key) {
                    // In place: the key keeps its own decoration (a comment above the first key
                    // lives there), and the value takes the old one's (`# my default` after it).
                    Some(item) => {
                        if let Some(old) = item.as_value() {
                            *new.decor_mut() = old.decor().clone();
                        }
                        *item = toml_edit::Item::Value(new);
                    }
                    None => {
                        self.doc.insert(key, toml_edit::Item::Value(new));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Merge the OpenHydra provider into Codex's `config.toml` and select it: `model_provider =
/// "openhydra"` and `model` = the declared model, else `openhydra/auto` (Codex needs one, and a
/// model of another provider's means nothing here). The key goes in `experimental_bearer_token`:
/// Codex otherwise reads a provider's key only from an environment variable, which a config file
/// can't set. With `catalog`, `model_catalog_json` points Codex at OpenHydra's model catalog
/// ([`crate::codex_catalog`]), which the caller has written beside the config. Idempotent; the
/// user's other settings and providers are left as written.
pub fn merge_codex_toml(existing: &str, api_base: &str, models: &[String], api_key: &str, catalog: bool) -> Result<(String, &'static str), String> {
    let mut d = codex_doc(existing)?;
    let had = d.has_provider();
    d.set_top("model_provider", Some(&json!(CODEX_PROVIDER)))?;
    d.set_top("model", Some(&json!(models.first().map_or(AUTO_MODEL, String::as_str))))?;
    if catalog {
        d.set_top("model_catalog_json", Some(&json!(crate::codex_catalog::CATALOG_FILE)))?;
    }
    d.set_provider(api_base, api_key)?;
    Ok((d.render(), if had { "updated" } else { "added" }))
}

/// Merge the OpenHydra entry into Continue's YAML `models:` list, keyed by `name: OpenHydra`
/// (idempotent — a re-run replaces our entry, never duplicates it, and leaves other models intact).
/// NOTE: serde_yaml round-trips structure but drops comments/formatting — the caller backs the file
/// up first and the UI warns.
pub fn merge_continue_yaml(existing: &str, api_base: &str, extra_models: &[String], api_key: &str) -> Result<(String, &'static str), String> {
    use serde_yaml::Value as Y;
    let mut root: Y = if existing.trim().is_empty() {
        Y::Mapping(serde_yaml::Mapping::new())
    } else {
        serde_yaml::from_str(existing).map_err(|e| format!("parse config.yaml: {e}"))?
    };
    let map = root.as_mapping_mut().ok_or("config.yaml is not a mapping")?;
    // Continue's config.yaml schema REQUIRES top-level `name` + `version`; the CLI/extension rejects
    // a file without them ("name: Required, version: Required"). On a fresh create we must supply
    // them — but never clobber a user's existing assistant `name`/`version`.
    let name_key = Y::String("name".into());
    if !map.contains_key(&name_key) {
        map.insert(name_key, Y::String("OpenHydra".into()));
    }
    let version_key = Y::String("version".into());
    if !map.contains_key(&version_key) {
        map.insert(version_key, Y::String("0.0.1".into()));
    }
    let models_key = Y::String("models".into());
    if !map.contains_key(&models_key) {
        map.insert(models_key.clone(), Y::Sequence(Vec::new()));
    }
    let seq = map
        .get_mut(&models_key)
        .and_then(|v| v.as_sequence_mut())
        .ok_or("`models` in config.yaml is not a list")?;
    let before = seq.len();
    // Remove all OUR prior entries (name starts with "OpenHydra"), keeping the user's other models,
    // then re-add: the auto entry + one per user-chosen model (each with a distinct `name:` Continue
    // shows in its picker).
    // Remove ONLY our own entries so a re-run replaces (not duplicates) them: the auto entry (old
    // exact `OpenHydra`, new `OpenHydra Auto`) and per-model entries (`OpenHydra: <id>`). Crucially do
    // NOT match on the prefix alone — a user model merely named e.g. `OpenHydra Local` must survive.
    seq.retain(|item| !is_our_continue_entry(item));
    let had = seq.len() != before;
    seq.push(continue_model_entry("OpenHydra Auto", AUTO_MODEL, api_base, api_key));
    for m in extra_models {
        seq.push(continue_model_entry(&format!("OpenHydra: {m}"), m, api_base, api_key));
    }
    let out = serde_yaml::to_string(&root).map_err(|e| e.to_string())?;
    Ok((out, if had { "updated" } else { "added" }))
}

fn continue_model_entry(name: &str, model: &str, api_base: &str, api_key: &str) -> serde_yaml::Value {
    use serde_yaml::Value as Y;
    let s = |x: &str| Y::String(x.to_string());
    let mut m = serde_yaml::Mapping::new();
    m.insert(s("name"), s(name));
    m.insert(s("provider"), s("openai"));
    m.insert(s("model"), s(model));
    m.insert(s("apiBase"), s(api_base));
    m.insert(s("apiKey"), s(api_key));
    m.insert(s("roles"), Y::Sequence(vec![s("chat"), s("edit"), s("apply")]));
    Y::Mapping(m)
}

/// Merge the OpenHydra endpoint into Hermes' `~/.hermes/config.yaml` active `model:` block
/// (provider=custom + base_url/api_key/name). Sets OpenHydra as Hermes' active model. Idempotent;
/// preserves any other `model:` sub-keys and all other top-level keys. Hermes appends
/// `/chat/completions` to `base_url`, so `api_base` ends in `/v1`. Schema verified against a live
/// `~/.hermes/config.yaml` (the model id field is `name`, not `model`). NOTE: serde_yaml drops
/// comments — the caller backs the file up first and the UI warns.
pub fn merge_hermes_yaml(existing: &str, api_base: &str, api_key: &str) -> Result<(String, &'static str), String> {
    use serde_yaml::Value as Y;
    let mut root: Y = if existing.trim().is_empty() {
        Y::Mapping(serde_yaml::Mapping::new())
    } else {
        serde_yaml::from_str(existing).map_err(|e| format!("parse config.yaml: {e}"))?
    };
    let map = root.as_mapping_mut().ok_or("config.yaml is not a mapping")?;
    let s = |x: &str| Y::String(x.to_string());
    let model_key = s("model");
    if !map.contains_key(&model_key) {
        map.insert(model_key.clone(), Y::Mapping(serde_yaml::Mapping::new()));
    }
    let model = map
        .get_mut(&model_key)
        .and_then(|v| v.as_mapping_mut())
        .ok_or("`model` in config.yaml is not a mapping")?;
    let had = model.contains_key(&s("base_url"));
    model.insert(s("provider"), s("custom"));
    model.insert(s("base_url"), s(api_base));
    model.insert(s("api_key"), s(api_key));
    model.insert(s("name"), s(AUTO_MODEL));
    let out = serde_yaml::to_string(&root).map_err(|e| e.to_string())?;
    Ok((out, if had { "updated" } else { "added" }))
}

/// Merge the OpenHydra provider into Pi's `~/.pi/agent/models.json`. Idempotent; only touches
/// `providers.openhydra`. Pi hot-reloads this file on `/model` (no restart). Model-entry shape
/// (`reasoning`/`input`/`cost`/`contextWindow`/`maxTokens`) verified against a live `models.json`.
pub fn merge_pi_models_json(existing: &str, api_base: &str, extra_models: &[String], api_key: &str) -> Result<(String, &'static str), String> {
    let mut root: Value = parse_json_or_empty(existing, "models.json")?;
    let obj = root.as_object_mut().ok_or("models.json is not a JSON object")?;
    let had = obj.get("providers").and_then(|p| p.get("openhydra")).is_some();
    let providers = obj.entry("providers").or_insert_with(|| json!({}));
    let providers = providers.as_object_mut().ok_or("`providers` in models.json is not an object")?;
    // Always declare bare `auto` (Pi splits `--model provider/model` on `/`, so `openhydra/auto`
    // would resolve to model `auto`; the gateway accepts `auto`). Then declare each user-chosen model
    // so it appears in Pi's own `/model` picker and the footer shows its name.
    let mut models = vec![pi_model_entry(AUTO_ID, "OpenHydra Auto")];
    for m in extra_models {
        models.push(pi_model_entry(m, m));
    }
    providers.insert(
        "openhydra".into(),
        json!({ "baseUrl": api_base, "apiKey": api_key, "api": "openai-completions", "models": models }),
    );
    Ok((to_json_pretty(&root)?, if had { "updated" } else { "added" }))
}

/// One Pi `models.json` entry in the rich shape Pi expects. `name` is what Pi's picker/footer shows.
fn pi_model_entry(id: &str, name: &str) -> Value {
    json!({
        "id": id,
        "name": name,
        "reasoning": false,
        "input": ["text"],
        "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
        "contextWindow": 128000,
        "maxTokens": 8192,
    })
}

fn parse_json_or_empty(existing: &str, what: &str) -> Result<Value, String> {
    if existing.trim().is_empty() {
        Ok(json!({}))
    } else {
        serde_json::from_str(existing).map_err(|e| format!("parse {what}: {e}"))
    }
}

fn to_json_pretty(v: &Value) -> Result<String, String> {
    serde_json::to_string_pretty(v).map_err(|e| e.to_string())
}

/// Merge dispatch: produce the new file content for a tool, given its existing content and the
/// gateway origin (`http://127.0.0.1:<port>`). `codex_catalog`: see [`merge_codex_toml`].
fn merge_for(kind: Kind, existing: &str, origin: &str, models: &[String], api_key: &str, codex_catalog: bool) -> Result<(String, &'static str), String> {
    let base = base_for(kind, origin);
    let models = declared(models);
    match kind {
        Kind::OpencodeJson => merge_opencode_json(existing, &base, &models, api_key),
        // Claude Code and Codex take one model: the first declared.
        Kind::ClaudeSettings => merge_claude_settings(existing, &base, api_key, &models),
        Kind::ContinueYaml => merge_continue_yaml(existing, &base, &models, api_key),
        // Hermes = one active `model:` block (no picker): always `openhydra/auto`.
        Kind::HermesYaml => merge_hermes_yaml(existing, &base, api_key),
        Kind::PiModelsJson => merge_pi_models_json(existing, &base, &models, api_key),
        Kind::CodexToml => merge_codex_toml(existing, &base, &models, api_key, codex_catalog),
    }
}

/// The declared models as the merges take them: trimmed, de-duplicated (order kept), without the
/// auto meta-model, which is always declared: a repeated `--model X` or an explicit `--model auto`
/// must not create duplicate entries. (What the CLI reports, so it says what was written.)
pub fn declared(models: &[String]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    models
        .iter()
        .map(|m| m.trim())
        .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case(AUTO_ID) && !m.eq_ignore_ascii_case(AUTO_MODEL))
        .filter(|m| seen.insert(m.to_string()))
        .map(str::to_string)
        .collect()
}

// ── Preview / apply ──────────────────────────────────────────────────────────

#[derive(Serialize)]
pub struct ConnectPreview {
    pub key: String,
    pub kind: String,
    pub path: String,
    /// "create" (no file yet) | "update" (merge into existing).
    pub action: String,
    /// The new full file content that Apply would write (for a diff/preview).
    pub preview: String,
    /// A caveat to surface before writing (e.g. YAML comment loss), if any.
    pub warning: Option<String>,
}

#[derive(Serialize)]
pub struct ConnectReport {
    pub key: String,
    pub path: String,
    /// Where the prior file was backed up (None when the file was freshly created).
    pub backup: Option<String>,
    /// "added" | "updated" — whether an OpenHydra block already existed.
    pub action: String,
    /// On Windows, what happened with the tool's installs inside WSL distros (one line each: the
    /// config written, or why a distro was left alone). Empty elsewhere.
    pub wsl: Vec<String>,
    /// Anything else worth telling the user (Codex: why its model catalog wasn't installed).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

fn read_existing(path: &Path) -> Result<String, String> {
    match std::fs::read_to_string(path) {
        Ok(s) => Ok(s),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(format!("read {}: {e}", path.display())),
    }
}

/// Compute (but don't write) what Connect would do for `key`, given the gateway `origin`.
pub fn preview(key: &str, origin: &str) -> Result<ConnectPreview, String> {
    preview_with_models(key, origin, &[])
}

/// As [`preview`], additionally declaring `models` (specific network model ids) in the tool's config
/// so they appear in its own model picker (OpenCode, Pi and Continue list them all; Claude Code and
/// Codex take the first as their one model).
pub fn preview_with_models(key: &str, origin: &str, models: &[String]) -> Result<ConnectPreview, String> {
    let spec = spec(key).ok_or_else(|| format!("unknown connector '{key}'"))?;
    let path = config_path(spec.kind).ok_or("cannot resolve home directory")?;
    let existing = read_existing(&path)?;
    let create = existing.trim().is_empty();
    let base = merge_base(spec.kind, &path, &existing, false)?;
    // Codex's catalog is installed when the Codex here can check it (see `apply_codex`).
    let catalog = spec.kind == Kind::CodexToml && resolve_tool_bin(spec.bins).is_some();
    let (preview, _action) = merge_for(spec.kind, &base, origin, models, &gateway_key::for_tools(), catalog)?;
    // serde_yaml drops comments/spacing on re-serialize, so any YAML-backed tool loses them on an
    // in-place merge (Continue and Hermes). JSON tools (opencode/pi) and Claude are unaffected.
    let mut warnings = Vec::new();
    if matches!(spec.kind, Kind::ContinueYaml | Kind::HermesYaml) && !create {
        let f = if spec.kind == Kind::HermesYaml { "Hermes'" } else { "Continue's" };
        warnings.push(format!("{f} config.yaml will be reformatted (comments/spacing are not preserved). The original is backed up."));
    }
    // On Windows Connect also writes the tool's config in each WSL distro it is installed in (with
    // mirrored networking): said up front, as the confirmation names only this file (review 26 Nov).
    if crate::connect_wsl::installed() {
        warnings.push(format!(
            "If {} is also installed inside WSL, its config there is wired too (with WSL's mirrored networking); Disconnect \
             undoes it. Looking starts each WSL distro that isn't running.",
            spec.label
        ));
    }
    let warning = (!warnings.is_empty()).then(|| warnings.join(" "));
    Ok(ConnectPreview {
        key: key.into(),
        kind: kind_str(spec.kind).into(),
        path: path.display().to_string(),
        action: if create { "create".into() } else { "update".into() },
        preview,
        warning,
    })
}

/// What Connect would write, for the app to show before it is done ("See what changes"): the file,
/// whether it is made or changed, any caveat, and the part of the content that is OpenHydra's, with
/// the local API key masked.
#[derive(Serialize)]
pub struct ConnectPlan {
    pub path: String,
    /// "create" | "update".
    pub action: String,
    pub warning: Option<String>,
    /// OpenHydra's entry as it would be written (the whole new file where the format can't show
    /// one entry alone), each character of the local API key replaced by `•`.
    pub content: String,
}

/// [`preview_with_models`] as a [`ConnectPlan`]: only OpenHydra's entry, the key masked. The rest of
/// the file is the user's own and may hold other secrets, so it isn't shown.
pub fn plan(key: &str, origin: &str, models: &[String]) -> Result<ConnectPlan, String> {
    let spec = spec(key).ok_or_else(|| format!("unknown connector '{key}'"))?;
    let p = preview_with_models(key, origin, models)?;
    plan_of(spec.kind, p, !declared(models).is_empty(), &gateway_key::for_tools())
}

/// [`plan`]'s last step: OpenHydra's part of `p`'s new content, `key` masked. When that part can't be
/// picked out, an error: never the whole file, which is the user's own and may hold other secrets.
fn plan_of(kind: Kind, p: ConnectPreview, models_declared: bool, key: &str) -> Result<ConnectPlan, String> {
    let ours = ours_only(kind, &p.preview, models_declared).ok_or("OpenHydra's part of the new config couldn't be shown on its own")?;
    Ok(ConnectPlan { path: p.path, action: p.action, warning: p.warning, content: mask_key(&ours, key) })
}

/// `content` with every occurrence of `key` replaced by as many `•` as it has characters, so the
/// layout stays as written.
pub fn mask_key(content: &str, key: &str) -> String {
    if key.is_empty() {
        return content.to_string();
    }
    content.replace(key, &"•".repeat(key.chars().count()))
}

/// The part of a tool's merged config that is OpenHydra's, in the file's own format: OpenCode's and
/// Pi's provider entry, Continue's model entries, Hermes' `model:` block, the Claude Code settings we
/// set, Codex's provider and the keys selecting it. `models_declared`: a model was chosen (Claude Code's
/// `model` and custom-option keys are ours only then). `None` when the content can't be read back.
fn ours_only(kind: Kind, merged: &str, models_declared: bool) -> Option<String> {
    match kind {
        Kind::OpencodeJson => {
            let v: Value = serde_json::from_str(merged).ok()?;
            let mut out = json!({ "provider": { "openhydra": v.get("provider")?.get("openhydra")?.clone() } });
            if let Some(m) = v.get("model").filter(|m| m.as_str().is_some_and(|m| m.starts_with("openhydra/"))) {
                out["model"] = m.clone();
            }
            to_json_pretty(&out).ok()
        }
        Kind::PiModelsJson => {
            let v: Value = serde_json::from_str(merged).ok()?;
            to_json_pretty(&json!({ "providers": { "openhydra": v.get("providers")?.get("openhydra")?.clone() } })).ok()
        }
        Kind::ClaudeSettings => {
            let v: Value = serde_json::from_str(merged).ok()?;
            let env = v.get("env")?.as_object()?;
            let mut ours = serde_json::Map::new();
            for k in ["ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"] {
                if let Some(x) = env.get(k) {
                    ours.insert(k.into(), x.clone());
                }
            }
            if models_declared {
                for k in ["ANTHROPIC_CUSTOM_MODEL_OPTION", "ANTHROPIC_CUSTOM_MODEL_OPTION_NAME"] {
                    if let Some(x) = env.get(k) {
                        ours.insert(k.into(), x.clone());
                    }
                }
            }
            let mut out = json!({ "env": Value::Object(ours) });
            if models_declared {
                if let Some(m) = v.get("model") {
                    out["model"] = m.clone();
                }
            }
            to_json_pretty(&out).ok()
        }
        Kind::ContinueYaml => {
            use serde_yaml::Value as Y;
            let v: Y = serde_yaml::from_str(merged).ok()?;
            let ours: Vec<Y> = v.get("models")?.as_sequence()?.iter().filter(|m| is_our_continue_entry(m)).cloned().collect();
            let mut out = serde_yaml::Mapping::new();
            out.insert(Y::String("models".into()), Y::Sequence(ours));
            serde_yaml::to_string(&Y::Mapping(out)).ok()
        }
        Kind::HermesYaml => {
            use serde_yaml::Value as Y;
            let v: Y = serde_yaml::from_str(merged).ok()?;
            let mut out = serde_yaml::Mapping::new();
            out.insert(Y::String("model".into()), v.get("model")?.clone());
            serde_yaml::to_string(&Y::Mapping(out)).ok()
        }
        Kind::CodexToml => {
            let d = codex_doc(merged).ok()?;
            let mut out = toml_edit::DocumentMut::new();
            for k in ["model_provider", "model", "model_catalog_json"] {
                if let Some(x) = d.doc.get(k).and_then(|i| i.as_value()) {
                    let mut x = x.clone();
                    x.decor_mut().clear();
                    out.insert(k, toml_edit::Item::Value(x));
                }
            }
            let provider = d.doc.get("model_providers")?.as_table_like()?.get(CODEX_PROVIDER)?.as_table_like()?;
            let mut table = toml_edit::Table::new();
            for (k, x) in provider.iter() {
                if let Some(x) = x.as_value() {
                    let mut x = x.clone();
                    x.decor_mut().clear();
                    table.insert(k, toml_edit::value(x));
                }
            }
            let mut parent = toml_edit::Table::new();
            parent.set_implicit(true);
            parent.insert(CODEX_PROVIDER, toml_edit::Item::Table(table));
            out.insert("model_providers", toml_edit::Item::Table(parent));
            Some(out.to_string())
        }
    }
}

/// The single, stable path holding the PRISTINE pre-OpenHydra file: `<file>.openhydra.bak`. One fixed
/// location (no numeric suffixes) so `apply` preserves the original untouched across re-connects and
/// `disconnect` can find + restore it.
fn backup_path(path: &Path) -> PathBuf {
    path.with_extension(format!(
        "{}.openhydra.bak",
        path.extension().and_then(|e| e.to_str()).unwrap_or("")
    ))
}

/// Beside the backup: the SHA-256 of the config exactly as OpenHydra last wrote it. Disconnect
/// restores the backup only while the file still matches it; once the user has edited the file
/// since, restoring would throw their edits away, so it strips our block instead (audit 11 Nov,
/// finding 9).
fn written_mark_path(path: &Path) -> PathBuf {
    path.with_extension(format!(
        "{}.openhydra.sum",
        path.extension().and_then(|e| e.to_str()).unwrap_or("")
    ))
}

fn content_digest(content: &str) -> String {
    use sha2::Digest;
    hex::encode(sha2::Sha256::digest(content.as_bytes()))
}

// ── Values we replace (rather than add) ──────────────────────────────────────
//
// Claude Code and Hermes have no block of their own for us: Connect overwrites keys the user may
// already have set (their own `ANTHROPIC_API_KEY`, their Hermes model). The pristine backup only
// gives those back while the file is exactly as we wrote it; once the user (or the tool) edits it,
// Disconnect strips our keys instead, and without this record their own values were lost with them.
// So the values a key held before we connected are kept beside the config in
// `<file>.openhydra.saved.json`, with the values we have written there, and Disconnect puts a
// user's value back wherever the key still holds one of ours.

/// The `(section, key)` pairs Connect overwrites in a tool's config (`section` "" = top level).
/// Empty for tools where we add a block of our own (OpenCode, Pi, Continue), which stripping
/// removes whole.
fn replaced_keys(kind: Kind) -> &'static [(&'static str, &'static str)] {
    match kind {
        Kind::ClaudeSettings => &[
            ("env", "ANTHROPIC_BASE_URL"),
            ("env", "ANTHROPIC_API_KEY"),
            ("env", "ANTHROPIC_AUTH_TOKEN"),
            ("env", "ANTHROPIC_CUSTOM_MODEL_OPTION"),
            ("env", "ANTHROPIC_CUSTOM_MODEL_OPTION_NAME"),
            ("", "model"),
        ],
        Kind::HermesYaml => &[("model", "provider"), ("model", "base_url"), ("model", "api_key"), ("model", "name")],
        Kind::CodexToml => &[("", "model_provider"), ("", "model"), ("", "model_catalog_json")],
        Kind::OpencodeJson | Kind::ContinueYaml | Kind::PiModelsJson => &[],
    }
}

/// The replaced keys that hold the model choice: on a re-connect they go back to the user's own
/// values first, so dropping the declared model drops it from the config too.
fn model_keys(kind: Kind) -> &'static [(&'static str, &'static str)] {
    match kind {
        Kind::ClaudeSettings => &[("", "model"), ("env", "ANTHROPIC_CUSTOM_MODEL_OPTION"), ("env", "ANTHROPIC_CUSTOM_MODEL_OPTION_NAME")],
        // The catalog is set again only when it is installed (and checked) again.
        Kind::CodexToml => &[("", "model_catalog_json")],
        _ => &[],
    }
}

fn saved_values_path(path: &Path) -> PathBuf {
    path.with_extension(format!(
        "{}.openhydra.saved.json",
        path.extension().and_then(|e| e.to_str()).unwrap_or("")
    ))
}

/// What `<file>.openhydra.saved.json` holds, keyed `section.key`: `saved` = the user's values from
/// before we connected (a key absent there was absent from the file); `written` = every value we
/// have put in that key since, so Disconnect can tell ours from one the user set afterwards.
#[derive(Default, serde::Serialize, serde::Deserialize)]
struct SavedValues {
    saved: serde_json::Map<String, Value>,
    written: std::collections::BTreeMap<String, Vec<Value>>,
}

/// At most this many written values are remembered per key (one per origin or key rotation).
const WRITTEN_KEEP: usize = 16;

fn read_saved_values(path: &Path) -> Option<SavedValues> {
    std::fs::read_to_string(saved_values_path(path)).ok().and_then(|s| serde_json::from_str(&s).ok())
}

fn record_key(section: &str, key: &str) -> String {
    format!("{section}.{key}")
}

/// The config as JSON, for reading values (YAML converted; Codex's TOML is read as text).
fn config_as_json(kind: Kind, content: &str) -> Result<Value, String> {
    if content.trim().is_empty() {
        return Ok(json!({}));
    }
    match kind {
        Kind::HermesYaml | Kind::ContinueYaml => {
            let y: serde_yaml::Value = serde_yaml::from_str(content).map_err(|e| format!("parse config.yaml: {e}"))?;
            serde_json::to_value(y).map_err(|e| format!("read config.yaml: {e}"))
        }
        _ => parse_json_or_empty(content, "config"),
    }
}

/// The value of `section.key` in `content`, if present.
fn get_value(kind: Kind, content: &str, section: &str, key: &str) -> Result<Option<Value>, String> {
    if kind == Kind::CodexToml {
        return Ok(if section.is_empty() { codex_doc(content)?.top(key) } else { None });
    }
    let root = config_as_json(kind, content)?;
    let scope = if section.is_empty() { Some(&root) } else { root.get(section) };
    Ok(scope.and_then(|s| s.get(key)).cloned())
}

/// `content` with `section.key` set to `value`, or removed (`None`). A section left empty by a
/// removal is removed too.
fn set_value(kind: Kind, content: &str, section: &str, key: &str, value: Option<&Value>) -> Result<String, String> {
    match kind {
        Kind::CodexToml => {
            let mut d = codex_doc(content)?;
            if section.is_empty() {
                d.set_top(key, value)?;
            }
            Ok(d.render())
        }
        Kind::HermesYaml | Kind::ContinueYaml => {
            use serde_yaml::Value as Y;
            let mut root: Y = if content.trim().is_empty() {
                Y::Mapping(serde_yaml::Mapping::new())
            } else {
                serde_yaml::from_str(content).map_err(|e| format!("parse config.yaml: {e}"))?
            };
            let map = root.as_mapping_mut().ok_or("config.yaml is not a mapping")?;
            let yv = value.map(serde_yaml::to_value).transpose().map_err(|e| e.to_string())?;
            let k = Y::String(key.into());
            if section.is_empty() {
                match yv {
                    Some(v) => drop(map.insert(k, v)),
                    None => drop(map.remove(&k)),
                }
            } else {
                let sk = Y::String(section.into());
                if yv.is_some() && !map.contains_key(&sk) {
                    map.insert(sk.clone(), Y::Mapping(serde_yaml::Mapping::new()));
                }
                if let Some(sec) = map.get_mut(&sk).and_then(|v| v.as_mapping_mut()) {
                    match yv {
                        Some(v) => drop(sec.insert(k, v)),
                        None => drop(sec.remove(&k)),
                    }
                    if sec.is_empty() {
                        map.remove(&sk);
                    }
                }
            }
            serde_yaml::to_string(&root).map_err(|e| e.to_string())
        }
        _ => {
            let mut root: Value = parse_json_or_empty(content, "config")?;
            let obj = root.as_object_mut().ok_or("the config is not a JSON object")?;
            if section.is_empty() {
                match value {
                    Some(v) => drop(obj.insert(key.into(), v.clone())),
                    None => drop(obj.remove(key)),
                }
            } else {
                if value.is_some() && !obj.contains_key(section) {
                    obj.insert(section.into(), json!({}));
                }
                if let Some(sec) = obj.get_mut(section).and_then(|v| v.as_object_mut()) {
                    match value {
                        Some(v) => drop(sec.insert(key.into(), v.clone())),
                        None => drop(sec.remove(key)),
                    }
                    if sec.is_empty() {
                        obj.remove(section);
                    }
                }
            }
            to_json_pretty(&root)
        }
    }
}

/// Whether `k` is, by its form alone, a gateway key of ours: one we generate, or the old
/// placeholder. A key set with `OPENHYDRA_API_KEY` can be anything, the user's own included, so it
/// is ours only where the record says we wrote it ([`is_our_value`]) or the config sends it to our
/// gateway ([`is_ours_here`]); equal to a key of the user's sent elsewhere, it once read as ours
/// and Disconnect deleted theirs (review 26 Nov, round 2).
fn is_our_key(k: &str) -> bool {
    gateway_key::is_ours(k)
}

/// Whether `content` is wired to OpenHydra: our block is there, or (for the tools whose keys we
/// overwrite) any of those keys still holds a value the record says we wrote. Review 26 Nov: going
/// by the one marker key alone (Claude Code's API key, Hermes' model name), a config the user had
/// changed only that key in read as not connected: Disconnect left the rest of our values in place,
/// and the next Connect saved them as the user's own, losing theirs for good.
///
/// Only keys whose values are ours alone count ([`marker_keys`]): Hermes' `provider: custom` or a
/// model name the user picked too is no sign of us (round 2). A marker counts when the record says
/// we wrote its value, or, where there is no record of it, when the value is one only we write (a
/// generated key, our provider's name, a gateway URL on this machine: [`is_our_value`]), so a
/// connection an older build made, with its key since changed by the user, still reads as ours.
fn wired(kind: Kind, content: &str, state: Option<&SavedValues>) -> bool {
    if has_openhydra_block(kind, content) {
        return true;
    }
    marker_keys(kind).iter().any(|(section, key)| {
        get_value(kind, content, section, key)
            .ok()
            .flatten()
            .is_some_and(|v| is_ours_here(kind, state, content, section, key, &v))
    })
}

/// [`wired`], but a config that doesn't parse is an error, not "not connected": Disconnect must not
/// report a file it couldn't read as having nothing of ours, and delete the record of the user's own
/// values with it (review 26 Nov, round 2).
fn wired_checked(kind: Kind, content: &str, state: Option<&SavedValues>) -> Result<bool, String> {
    config_parses(kind, content)?;
    Ok(wired(kind, content, state))
}

/// An error naming the file's problem when `content` (non-empty) doesn't parse as `kind`'s format.
fn config_parses(kind: Kind, content: &str) -> Result<(), String> {
    if content.trim().is_empty() {
        return Ok(());
    }
    match kind {
        Kind::CodexToml => codex_doc(content).map(drop),
        Kind::HermesYaml | Kind::ContinueYaml => {
            serde_yaml::from_str::<serde_yaml::Value>(content).map(drop).map_err(|e| format!("parse config.yaml: {e}"))
        }
        _ => parse_json_or_empty(content, "config").map(drop),
    }
}

/// The replaced keys that show a config is wired to us: those whose values only we write.
fn marker_keys(kind: Kind) -> &'static [(&'static str, &'static str)] {
    match kind {
        Kind::ClaudeSettings => &[
            ("env", "ANTHROPIC_BASE_URL"),
            ("env", "ANTHROPIC_API_KEY"),
            ("env", "ANTHROPIC_AUTH_TOKEN"),
            ("env", "ANTHROPIC_CUSTOM_MODEL_OPTION"),
        ],
        Kind::HermesYaml => &[("model", "base_url"), ("model", "api_key"), ("model", "name")],
        Kind::CodexToml => &[("", "model_provider"), ("", "model_catalog_json")],
        Kind::OpencodeJson | Kind::ContinueYaml | Kind::PiModelsJson => &[],
    }
}

/// Whether `url` is a gateway address on this machine (`http://127.0.0.1:…`, `localhost`, `[::1]`).
fn is_loopback_url(url: &str) -> bool {
    let rest = url.trim().strip_prefix("http://").or_else(|| url.trim().strip_prefix("https://")).unwrap_or("");
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    let name = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => host.rsplit_once(':').map_or(host, |(h, _)| h),
    };
    name == "127.0.0.1" || name == "::1" || name.eq_ignore_ascii_case("localhost")
}

/// Write a file that can hold a key (the user's own, or the gateway's) readable by its owner
/// only, from the moment it exists: `fs::write` then `chmod` left it world-readable in between.
///
/// Atomically (2 Dec 2026): the content goes to a temporary file beside it, synced, which then
/// replaces it, so a crash, a full disk or a failed write leaves the user's old file whole instead
/// of empty or cut short. A config that is a symlink (dotfiles) is written through: the file it
/// points to is replaced, and the link stays.
fn write_private(path: &Path, content: &str) -> Result<(), String> {
    use std::io::Write;
    let target = link_target(path);
    let dir = match target.parent() {
        Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let name = target.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = dir.join(format!(".{name}.openhydra-{}.tmp", std::process::id()));
    let _ = std::fs::remove_file(&tmp); // one an earlier crash left
    let written = (|| {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(content.as_bytes())?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, &target)
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("write {}: {e}", path.display()));
    }
    owner_only(&target);
    #[cfg(unix)]
    if let Ok(d) = std::fs::File::open(&dir) {
        let _ = d.sync_all(); // the rename itself, durable
    }
    Ok(())
}

/// The file a symlink at `path` points to (followed to the end), else `path` itself, so replacing
/// the file keeps the user's link. A dangling link resolves to where it points.
fn link_target(path: &Path) -> PathBuf {
    match std::fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_symlink() => std::fs::canonicalize(path).unwrap_or_else(|_| match std::fs::read_link(path) {
            Ok(to) if to.is_absolute() => to,
            Ok(to) => path.parent().map(|p| p.join(&to)).unwrap_or(to),
            Err(_) => path.to_path_buf(),
        }),
        _ => path.to_path_buf(),
    }
}

fn write_saved_values(path: &Path, state: &SavedValues) -> Result<(), String> {
    let body = serde_json::to_string_pretty(state).map_err(|e| e.to_string())?;
    write_private(&saved_values_path(path), &body)
}

/// Before the pristine backup is dropped, the user's own values of the keys we overwrote are saved
/// from it into the record (where it has none for them yet). Review 26 Nov: a connection an older
/// build made has no record, and the user's own key and proxy lived only in the backup, which a
/// later Connect or Disconnect deleted once the file had been edited.
fn absorb_backup(kind: Kind, path: &Path) -> Result<(), String> {
    if replaced_keys(kind).is_empty() {
        return Ok(());
    }
    let Ok(original) = std::fs::read_to_string(backup_path(path)) else { return Ok(()) };
    if wired(kind, &original, None) {
        return Ok(()); // not pristine: nothing of the user's to learn from it
    }
    let mut state = read_saved_values(path).unwrap_or_default();
    let mut changed = false;
    for (k, v) in replaced_values(kind, &original)? {
        if !state.saved.contains_key(&k) {
            state.saved.insert(k, v);
            changed = true;
        }
    }
    if changed {
        write_saved_values(path, &state)?;
    }
    Ok(())
}

/// The values of `content`'s replaced keys that are present, keyed `section.key`.
fn replaced_values(kind: Kind, content: &str) -> Result<serde_json::Map<String, Value>, String> {
    let mut out = serde_json::Map::new();
    for (section, key) in replaced_keys(kind) {
        if let Some(v) = get_value(kind, content, section, key)? {
            out.insert(record_key(section, key), v);
        }
    }
    Ok(out)
}

/// Record the replaced keys before `new_content` is written over `existing`: when we aren't
/// connected yet, `existing` holds the user's own values and they are saved; when we are, any
/// value of the user's set since (or before an older build connected, which kept no record) is
/// saved too, as it is about to be overwritten. The values `new_content` puts there are added to
/// `written`. Done before the config is written, so a write that fails part-way still finds its
/// values recognised as ours. The file can hold the user's own API key: owner-only.
fn record_replaced_values(kind: Kind, path: &Path, existing: &str, new_content: &str) -> Result<(), String> {
    if replaced_keys(kind).is_empty() {
        return Ok(());
    }
    let prior = read_saved_values(path);
    let connected = wired(kind, existing, prior.as_ref());
    let prior = if connected { prior } else { None };
    let mut state = SavedValues { saved: Default::default(), written: Default::default() };
    for (k, v) in replaced_values(kind, existing)? {
        let (section, key) = k.split_once('.').unwrap_or((&k, ""));
        if !connected || !is_ours_here(kind, prior.as_ref(), existing, section, key, &v) {
            state.saved.insert(k, v);
        }
    }
    if let Some(p) = prior {
        // What was saved first stands, unless a newer value of the user's replaced it above.
        for (k, v) in p.saved {
            state.saved.entry(k).or_insert(v);
        }
        state.written = p.written;
    }
    for (k, v) in replaced_values(kind, new_content)? {
        // A value of the user's that the merge left (or put back) in place isn't one of ours.
        if state.saved.get(&k) == Some(&v) {
            continue;
        }
        let seen = state.written.entry(k).or_default();
        if !seen.contains(&v) {
            seen.push(v);
        }
        if seen.len() > WRITTEN_KEEP {
            seen.remove(0);
        }
    }
    write_saved_values(path, &state)
}

/// Whether `value` in replaced key `section.key` is one OpenHydra put there: one recorded in
/// `state`, else what our merge always writes there. The base URL, written by every build, counts
/// as ours with no record at all (a connection an older build made); a key only newer builds write
/// (the model choice, the token) is ours only by the record.
fn is_our_value(kind: Kind, state: Option<&SavedValues>, section: &str, key: &str, value: &Value) -> bool {
    if state.and_then(|s| s.written.get(&record_key(section, key))).is_some_and(|w| w.contains(value)) {
        return true;
    }
    let s = value.as_str().unwrap_or_default();
    match (kind, key) {
        (_, "ANTHROPIC_API_KEY" | "ANTHROPIC_AUTH_TOKEN" | "api_key") => is_our_key(s),
        (Kind::HermesYaml, "name") => s == AUTO_MODEL,
        (Kind::HermesYaml, "provider") => s == "custom",
        (Kind::CodexToml, "model_provider") => s == CODEX_PROVIDER,
        (Kind::CodexToml, "model_catalog_json") => s == crate::codex_catalog::CATALOG_FILE,
        // Every build writes the base URL; with no record of what we wrote there (a connection an
        // older build made, its record perhaps only the values saved from its backup), a gateway on
        // this machine is ours. A proxy elsewhere is the user's (round 2: any URL counted).
        (_, "ANTHROPIC_BASE_URL" | "base_url") => {
            state.is_none_or(|s| !s.written.contains_key(&record_key(section, key))) && is_loopback_url(s)
        }
        _ => false,
    }
}

/// [`is_our_value`], also counting the gateway key `OPENHYDRA_API_KEY` sets (any string) as ours
/// where `content` sends it to our gateway: the same section's base URL is ours. A key sent to our
/// gateway is the gateway's key; one sent elsewhere stays the user's even when it's the same string
/// (round 2 dropped the equality outright, and a connection a released build made with a custom key,
/// which has no record, then kept our key on Disconnect, or lost the user's own; 26 Nov).
fn is_ours_here(kind: Kind, state: Option<&SavedValues>, content: &str, section: &str, key: &str, value: &Value) -> bool {
    if is_our_value(kind, state, section, key, value) {
        return true;
    }
    if !matches!(key, "ANTHROPIC_API_KEY" | "ANTHROPIC_AUTH_TOKEN" | "api_key") {
        return false;
    }
    let gateway_key = gateway_key::for_tools();
    if gateway_key.trim().is_empty() || value.as_str() != Some(gateway_key.as_str()) {
        return false;
    }
    let base = if kind == Kind::ClaudeSettings { "ANTHROPIC_BASE_URL" } else { "base_url" };
    get_value(kind, content, section, base).ok().flatten().is_some_and(|b| is_our_value(kind, state, section, base, &b))
}

/// Whether `content` still sends the tool's requests to us: our block, or our gateway URL in the
/// key that says where requests go. Only such a config needs the gateway key put back in it (26
/// Nov: refreshing every config with any mark of ours re-wired a Codex the user had taken off us by
/// hand, leaving only the catalog line).
fn routes_to_us(kind: Kind, content: &str, state: Option<&SavedValues>) -> bool {
    if has_openhydra_block(kind, content) {
        return true;
    }
    let (section, key) = match kind {
        Kind::ClaudeSettings => ("env", "ANTHROPIC_BASE_URL"),
        Kind::HermesYaml => ("model", "base_url"),
        _ => return false,
    };
    get_value(kind, content, section, key).ok().flatten().is_some_and(|v| is_our_value(kind, state, section, key, &v))
}

/// `content` with each of `keys` that still holds one of our values given back: the user's saved
/// value, or removed when they had none. A key the user has since set to a value of their own is
/// left alone.
fn revert_keys(kind: Kind, content: &str, state: Option<&SavedValues>, keys: &[(&str, &str)]) -> Result<String, String> {
    let mut out = content.to_string();
    for (section, key) in keys {
        let Some(v) = get_value(kind, &out, section, key)? else { continue };
        // Judged against the file as it was: the base URL, given back first, would otherwise
        // make our key look like one sent elsewhere.
        if !is_ours_here(kind, state, content, section, key, &v) {
            continue;
        }
        let saved = state.and_then(|s| s.saved.get(&record_key(section, key)));
        out = set_value(kind, &out, section, key, saved)?;
    }
    Ok(out)
}

/// What a merge starts from: the config as is, except that on a re-connect our model choice goes
/// back to the user's own first (the new choice, if any, is then merged in). With `keep_choice`,
/// the choice itself ([`choice_keys`]) stays and only the rest goes back: Codex's catalog setting is
/// set again only when the catalog is (round 2: kept as it was, a Connect that fell back to no
/// catalog left the config naming the catalog file it had just deleted, and Codex wouldn't start).
fn merge_base(kind: Kind, path: &Path, existing: &str, keep_choice: bool) -> Result<String, String> {
    let state = read_saved_values(path);
    let keys: Vec<(&str, &str)> = model_keys(kind)
        .iter()
        .filter(|k| !keep_choice || !choice_keys(kind).contains(k))
        .copied()
        .collect();
    if keys.is_empty() || !wired(kind, existing, state.as_ref()) {
        return Ok(existing.to_string());
    }
    revert_keys(kind, existing, state.as_ref(), &keys)
}

/// Write the OpenHydra block into `key`'s config, backing up any existing file first.
pub fn apply(key: &str, origin: &str) -> Result<ConnectReport, String> {
    apply_with_models(key, origin, &[])
}

/// As [`apply`], additionally declaring `models` (specific network model ids) in the tool's config so
/// they show in its own model picker (and its footer shows the name). OpenCode, Pi and Continue list
/// them all; Claude Code and Codex take the first as their one model.
pub fn apply_with_models(key: &str, origin: &str, models: &[String]) -> Result<ConnectReport, String> {
    let spec = spec(key).ok_or_else(|| format!("unknown connector '{key}'"))?;
    let path = config_path(spec.kind).ok_or("cannot resolve home directory")?;
    let mut report = apply_native_at(spec, &path, origin, models, false)?;
    // On Windows, the tool's installs inside WSL too (they read their own Linux home's config).
    report.wsl = crate::connect_wsl::apply(spec, origin, models);
    Ok(report)
}

/// [`apply_with_models`] for this system's own config only, never WSL's: for `launch` (which runs
/// the native tool) and the key refresh at the app's start. Looking inside a WSL distro starts it,
/// which only an explicit Connect should do.
pub fn apply_native(key: &str, origin: &str, models: &[String]) -> Result<ConnectReport, String> {
    let spec = spec(key).ok_or_else(|| format!("unknown connector '{key}'"))?;
    let path = config_path(spec.kind).ok_or("cannot resolve home directory")?;
    apply_native_at(spec, &path, origin, models, false)
}

/// [`apply_native`] for `openhydra launch <tool>` with no `--model`: the endpoint and key are
/// refreshed, the model choice is left as it is, whoever made it (review 26 Nov: a plain launch
/// re-applied the declared model, undoing a model the user had picked in the tool since). Not yet
/// connected, it connects with `openhydra/auto`, as before.
pub fn apply_native_keeping_model(key: &str, origin: &str) -> Result<ConnectReport, String> {
    let spec = spec(key).ok_or_else(|| format!("unknown connector '{key}'"))?;
    let path = config_path(spec.kind).ok_or("cannot resolve home directory")?;
    let existing = read_existing(&path)?;
    let keep = !choice_keys(spec.kind).is_empty() && wired(spec.kind, &existing, read_saved_values(&path).as_ref());
    let models = if keep { declared_models(key) } else { Vec::new() };
    apply_native_at(spec, &path, origin, &models, keep)
}

/// The keys holding a single-model tool's model choice, which [`apply_native_keeping_model`] leaves
/// as they are.
fn choice_keys(kind: Kind) -> &'static [(&'static str, &'static str)] {
    match kind {
        Kind::ClaudeSettings => &[("", "model"), ("env", "ANTHROPIC_CUSTOM_MODEL_OPTION"), ("env", "ANTHROPIC_CUSTOM_MODEL_OPTION_NAME")],
        Kind::CodexToml => &[("", "model")],
        _ => &[],
    }
}

/// [`apply_at`] for a config this machine's own tool reads: Codex's also gets its model catalog.
fn apply_native_at(spec: &ToolSpec, path: &Path, origin: &str, models: &[String], keep_choice: bool) -> Result<ConnectReport, String> {
    if spec.kind == Kind::CodexToml {
        apply_codex(spec, path, origin, models, keep_choice)
    } else {
        apply_at_with(spec, path, origin, models, false, keep_choice)
    }
}

/// Connect Codex with OpenHydra's model catalog ([`crate::codex_catalog`]) beside its config. A
/// catalog Codex can't parse stops Codex from starting, so the installed Codex loads its models
/// with the new config first; when it can't (or there's no Codex here to ask, or a file of the
/// user's has the catalog's name), Codex is connected without one, as before, and a note says why.
fn apply_codex(spec: &ToolSpec, path: &Path, origin: &str, models: &[String], keep_choice: bool) -> Result<ConnectReport, String> {
    let declared = declared(models);
    // The model Codex will ask for: the one kept as it is, else the declared one, else auto.
    let kept = keep_choice
        .then(|| read_existing(path).ok().and_then(|c| get_value(Kind::CodexToml, &c, "", "model").ok().flatten()))
        .flatten()
        .and_then(|v| v.as_str().map(str::to_string));
    let selected = kept.clone().or_else(|| declared.first().cloned()).unwrap_or_else(|| AUTO_MODEL.to_string());
    let mut entries = vec![(AUTO_MODEL.to_string(), "OpenHydra Auto".to_string())];
    entries.extend(declared.iter().map(|m| (m.clone(), m.clone())));
    if !entries.iter().any(|(slug, _)| *slug == selected) {
        entries.push((selected.clone(), selected.clone()));
    }
    let without = |note: Option<String>| -> Result<ConnectReport, String> {
        let mut r = apply_at_with(spec, path, origin, models, false, keep_choice)?;
        if !names_catalog(path) {
            crate::codex_catalog::remove(path);
        }
        r.notes.extend(note);
        Ok(r)
    };
    let Some(codex) = resolve_tool_bin(spec.bins) else {
        return without(Some("Codex isn't installed here, so its model catalog wasn't added (it needs Codex to check it).".into()));
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    if !crate::codex_catalog::write(path, &entries)? {
        return without(Some(format!(
            "A file of yours is already named {}, so OpenHydra's model catalog wasn't added.",
            crate::codex_catalog::CATALOG_FILE
        )));
    }
    let report = apply_at_with(spec, path, origin, models, true, keep_choice)?;
    match crate::codex_catalog::check(&codex, path, &selected) {
        Ok(()) => Ok(report),
        Err(e) => {
            // The second write is over our own first one: what this Connect did is what the first said.
            let mut r = without(None)?;
            // A Codex that won't load its config without the catalog either can't run here at all:
            // the catalog isn't what's wrong, and the note says so (round 2).
            let note = if crate::codex_catalog::loads(&codex, path) {
                format!("{}. Codex is connected without OpenHydra's model catalog.", e.trim_end_matches('.'))
            } else {
                // Codex's own words, without the check's "…with OpenHydra's model catalog" framing,
                // which here would say the opposite of the note (seen in the app, 26 Nov).
                let why = e.split_once(": ").map_or(e.as_str(), |(_, m)| m).trim_end_matches('.');
                format!(
                    "Codex here can't load its config, with or without OpenHydra's model catalog ({why}), so the catalog wasn't \
                     added. Codex is connected; fix that setting and it will start."
                )
            };
            r.notes.push(note);
            r.action = report.action;
            r.backup = report.backup;
            Ok(r)
        }
    }
}

/// Re-wire the config at `path` with the current gateway key and `origin`, keeping the models it
/// declares and the model choice as they are: the key refresh, for a WSL distro's config.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn refresh_at(spec: &ToolSpec, path: &Path, origin: &str) -> Result<ConnectReport, String> {
    let existing = read_existing(path)?;
    let keep = !choice_keys(spec.kind).is_empty() && wired(spec.kind, &existing, read_saved_values(path).as_ref());
    apply_at_with(spec, path, origin, &declared_models_at(spec, path), false, keep)
}

/// Whether the config at `path` is wired to us but lacks `api_key` (see [`needs_key_refresh`]).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn needs_key_refresh_at(kind: Kind, path: &Path, api_key: &str) -> bool {
    read_existing(path).is_ok_and(|c| routes_to_us(kind, &c, read_saved_values(path).as_ref()) && !c.contains(api_key))
}

/// [`apply_with_models`] for the config file at `path`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn apply_at(spec: &ToolSpec, path: &Path, origin: &str, models: &[String]) -> Result<ConnectReport, String> {
    apply_at_with(spec, path, origin, models, false, false)
}

/// [`apply_at`]; `codex_catalog`: see [`merge_codex_toml`].
/// `keep_choice`: the tool's model choice ([`choice_keys`]) stays as it is in the file.
fn apply_at_with(spec: &ToolSpec, path: &Path, origin: &str, models: &[String], codex_catalog: bool, keep_choice: bool) -> Result<ConnectReport, String> {
    let path = path.to_path_buf();
    let existing = read_existing(&path)?;
    let base = merge_base(spec.kind, &path, &existing, keep_choice)?;
    let (mut new_content, action) = merge_for(spec.kind, &base, origin, models, &gateway_key::for_tools(), codex_catalog)?;
    if keep_choice {
        for (section, key) in choice_keys(spec.kind) {
            let was = get_value(spec.kind, &existing, section, key)?;
            new_content = set_value(spec.kind, &new_content, section, key, was.as_ref())?;
        }
    }

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    // Back up the PRISTINE pre-OpenHydra file exactly once — only if a non-empty file exists that does
    // NOT already contain our block (so the backup can never capture an already-wired state, e.g. from a
    // second apply on a file we created), AND we haven't backed it up before. `disconnect` restores it.
    let bak = backup_path(&path);
    // A backup stands for the user's file only while the config is still exactly what we last wrote.
    // Once they've edited it (or removed our block, or the file), it's stale: drop it, so Disconnect
    // strips our block instead of restoring it over their edits (review 11 Nov: a re-wire used to
    // re-mark their edited file as ours, and Disconnect then restored the old backup).
    let mark = written_mark_path(&path);
    if bak.exists() && !std::fs::read_to_string(&mark).is_ok_and(|m| m.trim() == content_digest(&existing)) {
        absorb_backup(spec.kind, &path)?;
        let _ = std::fs::remove_file(&bak);
        let _ = std::fs::remove_file(&mark);
    }
    let backup = if !existing.trim().is_empty() && !bak.exists() && !wired(spec.kind, &existing, read_saved_values(&path).as_ref()) {
        write_private(&bak, &existing)?;
        Some(bak.display().to_string())
    } else if bak.exists() {
        Some(bak.display().to_string())
    } else {
        None
    };
    record_replaced_values(spec.kind, &path, &existing, &new_content)?;
    // The config now carries the gateway key: readable by its owner only.
    write_private(&path, &new_content)?;
    if backup.is_some() {
        if std::fs::write(&mark, content_digest(&new_content)).is_ok() {
            owner_only(&mark);
        }
    }
    Ok(ConnectReport { key: spec.key.into(), path: path.display().to_string(), backup, action: action.into(), wsl: Vec::new(), notes: Vec::new() })
}

/// Restrict `path` to its owner (0600) on unix. Best effort: a tool config the user made unreadable
/// to us would already have failed to read.
fn owner_only(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// Whether `key`'s tool is wired to OpenHydra but its config doesn't carry `api_key` (an older build's
/// `oh-local` placeholder, or a previous key), so the gateway would refuse its requests.
pub fn needs_key_refresh(key: &str, api_key: &str) -> bool {
    let Some(spec) = spec(key) else { return false };
    let Some(path) = config_path(spec.kind) else { return false };
    needs_key_refresh_at(spec.kind, &path, api_key)
}

/// Re-apply every connected tool whose config lacks the current gateway key, keeping the models it
/// declares. Returns (tool, outcome) for each one rewritten.
pub fn refresh_keys(origin: &str) -> Vec<(String, Result<ConnectReport, String>)> {
    let api_key = gateway_key::for_tools();
    let mut out: Vec<_> = TOOLS
        .iter()
        .filter(|t| needs_key_refresh(t.key, &api_key))
        // A single-model tool keeps the model it's set to (one the user picked in it since, too).
        .map(|t| {
            let r = if choice_keys(t.kind).is_empty() { apply_native(t.key, origin, &declared_models(t.key)) } else { apply_native_keeping_model(t.key, origin) };
            (t.key.to_string(), r)
        })
        .collect();
    // On Windows, WSL configs too, in distros already running (review 26 Nov: they kept the old key
    // and were refused); a stopped distro isn't started for it, and gets the key at its next Connect.
    out.extend(crate::connect_wsl::refresh_running(origin, &api_key));
    out
}

/// Whether `content` already contains OpenHydra's block for `kind` — mirrors the exact markers each
/// merge uses for its "added vs updated" decision. Drives the desktop card's connected state and the
/// disconnect no-op guard.
fn has_openhydra_block(kind: Kind, content: &str) -> bool {
    if content.trim().is_empty() {
        return false;
    }
    match kind {
        Kind::CodexToml => codex_doc(content).is_ok_and(|d| d.has_provider()),
        Kind::OpencodeJson => serde_json::from_str::<Value>(content)
            .ok()
            .and_then(|v| v.get("provider").and_then(|p| p.get("openhydra")).cloned())
            .is_some(),
        Kind::PiModelsJson => serde_json::from_str::<Value>(content)
            .ok()
            .and_then(|v| v.get("providers").and_then(|p| p.get("openhydra")).cloned())
            .is_some(),
        // Claude shares no provider block — only an `env`. Key off OUR api key (the gateway key, or the
        // old `oh-local` placeholder),
        // NOT the mere presence of ANTHROPIC_BASE_URL: a user pointing Claude Code at their own proxy
        // has ANTHROPIC_BASE_URL set but is NOT connected to us — treating that as "connected" would let
        // Disconnect delete their settings.json.
        Kind::ClaudeSettings => serde_json::from_str::<Value>(content)
            .ok()
            .and_then(|v| v.get("env").and_then(|e| e.get("ANTHROPIC_API_KEY")).and_then(|k| k.as_str().map(str::to_string)))
            .is_some_and(|k| is_our_key(&k)),
        Kind::HermesYaml => serde_yaml::from_str::<serde_yaml::Value>(content)
            .ok()
            .and_then(|v| v.get("model").and_then(|m| m.get("name")).and_then(|n| n.as_str().map(str::to_string)))
            .map(|name| name == AUTO_MODEL)
            .unwrap_or(false),
        // Match ONLY our own entries — the SAME precise predicate `merge_continue_yaml` uses to retain
        // (never a bare `starts_with("OpenHydra")`, or a user's model named "OpenHydra Local" reads as us).
        Kind::ContinueYaml => serde_yaml::from_str::<serde_yaml::Value>(content)
            .ok()
            .and_then(|v| v.get("models").and_then(|m| m.as_sequence().cloned()))
            .map(|seq| seq.iter().any(is_our_continue_entry))
            .unwrap_or(false),
    }
}

/// Whether a Continue `models:` entry is one WE wrote (auto or a per-model `OpenHydra: <id>`).
fn is_our_continue_entry(item: &serde_yaml::Value) -> bool {
    item.get("name")
        .and_then(|n| n.as_str())
        .map(|n| n == "OpenHydra" || n == "OpenHydra Auto" || n.starts_with("OpenHydra: "))
        .unwrap_or(false)
}

/// Why `key`'s config can't be read, if it can't: it doesn't parse, or the file can't be opened.
/// Neither Connect nor Disconnect can work on it until the user fixes it, and the app says so
/// rather than showing the tool as not connected (26 Nov: with our provider still in a broken
/// file, the card offered Connect, which failed in a toast too brief to read).
pub fn config_problem(key: &str) -> Option<String> {
    let spec = spec(key)?;
    let path = config_path(spec.kind)?;
    match read_existing(&path) {
        Ok(c) => config_parses(spec.kind, &c).err(),
        Err(e) => Some(e),
    }
}

/// Whether `key`'s config currently contains the OpenHydra block (i.e. the tool is wired to us).
pub fn is_connected(key: &str) -> bool {
    let Some(spec) = spec(key) else { return false };
    let Some(path) = config_path(spec.kind) else { return false };
    read_existing(&path).map(|c| wired(spec.kind, &c, read_saved_values(&path).as_ref())).unwrap_or(false)
}

/// The model a single-model tool (Claude Code, Codex) is set to ask for, whoever set it: `None`
/// for `auto`, for none, and for Claude Code's own ids and aliases (which OpenHydra answers with a
/// model of its choosing).
pub fn configured_model(key: &str) -> Option<String> {
    let spec = spec(key).filter(|s| s.single_model)?;
    let path = config_path(spec.kind)?;
    let content = read_existing(&path).ok()?;
    let m = get_value(spec.kind, &content, "", "model").ok()??.as_str()?.trim().to_string();
    let lower = m.to_ascii_lowercase();
    let claude_own = spec.kind == Kind::ClaudeSettings
        && (lower.starts_with("claude") || ["opus", "sonnet", "haiku", "default", "opusplan", "best"].contains(&lower.split('[').next().unwrap_or("")));
    (!m.is_empty() && !lower.eq_ignore_ascii_case(AUTO_MODEL) && lower != AUTO_ID && !claude_own).then_some(m)
}

/// The specific network models already declared in `key`'s config picker (excludes the always-on
/// `auto`). Lets the desktop selector pre-populate, so a re-Connect doesn't silently drop them.
pub fn declared_models(key: &str) -> Vec<String> {
    let Some(spec) = spec(key) else { return vec![] };
    let Some(path) = config_path(spec.kind) else { return vec![] };
    declared_models_at(spec, &path)
}

/// [`declared_models`] for the config file at `path` (a WSL distro's, say).
pub(crate) fn declared_models_at(spec: &ToolSpec, path: &Path) -> Vec<String> {
    let path = path.to_path_buf();
    let Ok(content) = read_existing(&path) else { return vec![] };
    if content.trim().is_empty() {
        return vec![];
    }
    match spec.kind {
        Kind::OpencodeJson => serde_json::from_str::<Value>(&content)
            .ok()
            .and_then(|v| v.get("provider").and_then(|p| p.get("openhydra")).and_then(|o| o.get("models")).and_then(|m| m.as_object().cloned()))
            .map(|m| m.keys().filter(|k| *k != AUTO_ID).cloned().collect())
            .unwrap_or_default(),
        Kind::PiModelsJson => serde_json::from_str::<Value>(&content)
            .ok()
            .and_then(|v| v.get("providers").and_then(|p| p.get("openhydra")).and_then(|o| o.get("models")).and_then(|m| m.as_array().cloned()))
            .map(|arr| arr.iter().filter_map(|e| e.get("id").and_then(|i| i.as_str())).filter(|id| *id != AUTO_ID).map(String::from).collect())
            .unwrap_or_default(),
        Kind::ContinueYaml => serde_yaml::from_str::<serde_yaml::Value>(&content)
            .ok()
            .and_then(|v| v.get("models").and_then(|m| m.as_sequence().cloned()))
            .map(|seq| seq.iter().filter_map(|e| e.get("name").and_then(|n| n.as_str()).and_then(|n| n.strip_prefix("OpenHydra: ")).map(String::from)).collect())
            .unwrap_or_default(),
        // One model, ours only while the record says we wrote it (not one the user picked since).
        // For Claude Code, the `/model` list entry we added counts too: it is still declared after
        // the user switches to another model in Claude Code (review 26 Nov).
        Kind::ClaudeSettings | Kind::CodexToml => {
            let state = read_saved_values(&path);
            let ours = |section: &str, key: &str| {
                get_value(spec.kind, &content, section, key)
                    .ok()
                    .flatten()
                    .filter(|m| is_our_value(spec.kind, state.as_ref(), section, key, m))
                    .and_then(|m| m.as_str().map(str::to_string))
                    .filter(|m| !m.eq_ignore_ascii_case(AUTO_MODEL) && !m.eq_ignore_ascii_case(AUTO_ID))
            };
            let option = || if spec.kind == Kind::ClaudeSettings { ours("env", "ANTHROPIC_CUSTOM_MODEL_OPTION") } else { None };
            ours("", "model").or_else(option).into_iter().collect()
        }
        Kind::HermesYaml => vec![],
    }
}

#[derive(Serialize)]
pub struct DisconnectReport {
    pub key: String,
    pub path: String,
    /// On Windows, the WSL distros' configs undone too (one line each). Empty elsewhere.
    pub wsl: Vec<String>,
    /// "restored" (pristine backup put back) | "stripped" (our block removed, user's own content kept)
    /// | "removed" (a file that was only ours is deleted) | "not-connected" (nothing to undo).
    pub action: String,
}

/// Remove ONLY OpenHydra's block from `content` for `kind`, leaving the user's own config intact.
/// The inverse of the merge writers; used by [`disconnect`] when there's no pristine backup to restore.
/// For the keys Connect overwrote (Claude Code's `env` and `model`, Hermes' `model:`, Codex's
/// `model_provider` / `model`), `state` gives the user's own values back; see [`revert_keys`].
fn strip_openhydra_block(kind: Kind, content: &str, state: Option<&SavedValues>) -> Result<String, String> {
    use serde_yaml::Value as Y;
    match kind {
        Kind::OpencodeJson => {
            let mut root: Value = parse_json_or_empty(content, "opencode.json")?;
            if let Some(obj) = root.as_object_mut() {
                if let Some(prov) = obj.get_mut("provider").and_then(|p| p.as_object_mut()) {
                    prov.remove("openhydra");
                    if prov.is_empty() {
                        obj.remove("provider");
                    }
                }
                if obj.get("model").and_then(|m| m.as_str()) == Some(&format!("openhydra/{AUTO_ID}")) {
                    obj.remove("model");
                }
            }
            to_json_pretty(&root)
        }
        Kind::PiModelsJson => {
            let mut root: Value = parse_json_or_empty(content, "models.json")?;
            if let Some(obj) = root.as_object_mut() {
                if let Some(prov) = obj.get_mut("providers").and_then(|p| p.as_object_mut()) {
                    prov.remove("openhydra");
                    if prov.is_empty() {
                        obj.remove("providers");
                    }
                }
            }
            to_json_pretty(&root)
        }
        // Only our wiring is undone, key by key (`revert_keys` leaves a key holding a value of the
        // user's). Without a record, only a file whose key is ours counts (a user's own proxy never).
        Kind::ClaudeSettings => {
            let ours = get_value(kind, content, "env", "ANTHROPIC_API_KEY")?
                .is_some_and(|k| is_ours_here(kind, None, content, "env", "ANTHROPIC_API_KEY", &k));
            if !ours && state.is_none() {
                return to_json_pretty(&parse_json_or_empty(content, "settings.json")?);
            }
            revert_keys(kind, content, state, replaced_keys(kind))
        }
        // Likewise; without a record, only our active model (`name: openhydra/auto`) counts.
        Kind::HermesYaml => {
            let ours = get_value(kind, content, "model", "name")?.is_some_and(|n| n == AUTO_MODEL);
            if !ours && state.is_none() {
                let root: Y = if content.trim().is_empty() {
                    Y::Mapping(serde_yaml::Mapping::new())
                } else {
                    serde_yaml::from_str(content).map_err(|e| format!("parse config.yaml: {e}"))?
                };
                return serde_yaml::to_string(&root).map_err(|e| e.to_string());
            }
            // `provider: custom` is ours only beside our base URL: with the user's own endpoint
            // there, it is theirs (round 2).
            let base_ours = get_value(kind, content, "model", "base_url")?.is_some_and(|v| is_our_value(kind, state, "model", "base_url", &v));
            let keys: Vec<(&str, &str)> = replaced_keys(kind).iter().filter(|k| base_ours || k.1 != "provider").copied().collect();
            revert_keys(kind, content, state, &keys)
        }
        // Our provider table goes; `model_provider` / `model` go back to the user's.
        Kind::CodexToml => {
            let mut d = codex_doc(content)?;
            d.remove_provider();
            revert_keys(kind, &d.render(), state, replaced_keys(kind))
        }
        Kind::ContinueYaml => {
            let mut root: Y = if content.trim().is_empty() {
                Y::Mapping(serde_yaml::Mapping::new())
            } else {
                serde_yaml::from_str(content).map_err(|e| format!("parse config.yaml: {e}"))?
            };
            if let Some(map) = root.as_mapping_mut() {
                if let Some(seq) = map.get_mut(&Y::String("models".into())).and_then(|v| v.as_sequence_mut()) {
                    seq.retain(|item| !is_our_continue_entry(item));
                }
            }
            serde_yaml::to_string(&root).map_err(|e| e.to_string())
        }
    }
}

/// After stripping, is the file just OpenHydra's own scaffolding (so it can be removed rather than
/// left as an empty shell)? Errs on the safe side — an unparseable/ambiguous remainder is NOT "ours".
fn is_ours_only(kind: Kind, stripped: &str) -> bool {
    if stripped.trim().is_empty() {
        return true;
    }
    match kind {
        // Anything left (even comments) is the user's.
        Kind::CodexToml => false,
        // We add `$schema` on a fresh create; anything else is the user's.
        Kind::OpencodeJson => serde_json::from_str::<Value>(stripped)
            .ok()
            .and_then(|v| v.as_object().cloned())
            .map(|o| o.keys().all(|k| k == "$schema"))
            .unwrap_or(false),
        Kind::PiModelsJson | Kind::ClaudeSettings => serde_json::from_str::<Value>(stripped)
            .ok()
            .and_then(|v| v.as_object().cloned())
            .map(|o| o.is_empty())
            .unwrap_or(false),
        Kind::HermesYaml => serde_yaml::from_str::<serde_yaml::Value>(stripped)
            .ok()
            .and_then(|v| v.as_mapping().cloned())
            .map(|m| m.is_empty())
            .unwrap_or(false),
        // We add `name: OpenHydra` + `version: 0.0.1` + an empty `models:` on a fresh create.
        Kind::ContinueYaml => serde_yaml::from_str::<serde_yaml::Value>(stripped)
            .ok()
            .and_then(|v| v.as_mapping().cloned())
            .map(|m| {
                m.iter().all(|(k, val)| {
                    let ks = k.as_str().unwrap_or("");
                    (ks == "name" && val.as_str() == Some("OpenHydra"))
                        || (ks == "version" && val.as_str() == Some("0.0.1"))
                        || (ks == "models" && val.as_sequence().map(|s| s.is_empty()).unwrap_or(false))
                })
            })
            .unwrap_or(false),
    }
}

/// Undo [`apply`] for `key`. Prefers restoring the pristine pre-OpenHydra backup (exact original
/// bytes/formatting); otherwise strips ONLY our block, preserving any of the user's own content, and
/// deletes the file only when nothing but our scaffolding is left. Never deletes a file with user data.
pub fn disconnect(key: &str) -> Result<DisconnectReport, String> {
    let spec = spec(key).ok_or_else(|| format!("unknown connector '{key}'"))?;
    let path = config_path(spec.kind).ok_or("cannot resolve home directory")?;
    let native = disconnect_at(spec, &path);
    // Only once the config no longer names it: a catalog named but missing stops Codex from
    // starting (review 26 Nov: it was deleted even when Disconnect found nothing to undo).
    if spec.kind == Kind::CodexToml && !names_catalog(&path) {
        crate::codex_catalog::remove(&path);
    }
    // WSL's configs are undone even when this system's own couldn't be (it won't parse, say).
    let wsl = crate::connect_wsl::disconnect(spec);
    let mut report = native.map_err(|e| {
        // The WSL distros' outcomes still reach the user when this system's own config failed.
        if wsl.is_empty() { e } else { format!("{e}\nWSL: {}", wsl.join("; ")) }
    })?;
    report.wsl = wsl;
    Ok(report)
}

/// Whether Codex's config at `path` names OpenHydra's model catalog (an unreadable config counts
/// as naming it: the catalog stays).
fn names_catalog(path: &Path) -> bool {
    match read_existing(path) {
        Ok(c) => get_value(Kind::CodexToml, &c, "", "model_catalog_json")
            .map(|v| v.is_some_and(|v| v == crate::codex_catalog::CATALOG_FILE))
            .unwrap_or(true),
        Err(_) => true,
    }
}

/// [`disconnect`] for the config file at `path`.
pub(crate) fn disconnect_at(spec: &ToolSpec, path: &Path) -> Result<DisconnectReport, String> {
    let path = path.to_path_buf();
    let report = |action: &str| DisconnectReport {
        key: spec.key.into(),
        path: path.display().to_string(),
        wsl: Vec::new(),
        action: action.into(),
    };

    let existing = read_existing(&path)?;
    if !wired_checked(spec.kind, &existing, read_saved_values(&path).as_ref())? {
        // Nothing of ours is left: a record (it can hold the user's own key) has no more use.
        let _ = std::fs::remove_file(saved_values_path(&path));
        return Ok(report("not-connected"));
    }

    // Prefer the pristine backup (exact bytes), but only while the file is exactly what we last
    // wrote (no edits of the user's since) and the backup doesn't itself contain our block.
    let bak = backup_path(&path);
    let mark = written_mark_path(&path);
    let unchanged_since_we_wrote = std::fs::read_to_string(&mark).is_ok_and(|m| m.trim() == content_digest(&existing));
    let _ = std::fs::remove_file(&mark);
    if bak.exists() {
        if let Some(original) = std::fs::read_to_string(&bak).ok().filter(|_| unchanged_since_we_wrote) {
            if !has_openhydra_block(spec.kind, &original) {
                write_private(&path, &original).map_err(|e| format!("restore: {e}"))?;
                let _ = std::fs::remove_file(&bak);
                let _ = std::fs::remove_file(saved_values_path(&path));
                return Ok(report("restored"));
            }
        }
        absorb_backup(spec.kind, &path)?; // the user's own values in it, before it goes
        let _ = std::fs::remove_file(&bak); // edited since, non-pristine or unreadable: strip instead
    }

    // No pristine backup: surgically remove only our block, keeping any user content, and give back
    // the user's own values of the keys we overwrote.
    let state = read_saved_values(&path);
    let stripped = strip_openhydra_block(spec.kind, &existing, state.as_ref())?;
    let action = if is_ours_only(spec.kind, &stripped) {
        std::fs::remove_file(&path).map_err(|e| format!("remove {}: {e}", path.display()))?;
        "removed"
    } else {
        write_private(&path, &stripped)?;
        "stripped"
    };
    // Only once the config is back to the user's: a failed write leaves the record for a retry.
    let _ = std::fs::remove_file(saved_values_path(&path));
    Ok(report(action))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// C7 (live test 7 Dec): the plan the app shows holds only OpenHydra's entry, never the user's
    /// other settings or keys, and the local API key is masked character for character.
    #[test]
    fn a_plan_shows_only_our_entry_with_the_key_masked() {
        let key = "ohk-secret123";
        let mask = "•".repeat(key.chars().count());
        let models = vec!["qwen3:8b".to_string()];
        let check = |kind: Kind, merged: &str, declared: bool, must: &[&str]| {
            let ours = mask_key(&ours_only(kind, merged, declared).unwrap_or_else(|| panic!("{}: {merged}", kind_str(kind))), key);
            assert!(!ours.contains(key) && ours.contains(&mask), "{}: {ours}", kind_str(kind));
            assert!(!ours.contains("user-secret") && !ours.contains("theirs"), "{} shows the user's own: {ours}", kind_str(kind));
            for m in must {
                assert!(ours.contains(m), "{} lacks {m}: {ours}", kind_str(kind));
            }
            ours
        };
        let base = "http://127.0.0.1:16527/v1";
        let (m, _) = merge_opencode_json(r#"{"provider":{"theirs":{"options":{"apiKey":"user-secret"}}},"model":"theirs/x"}"#, base, &models, key).unwrap();
        let o = check(Kind::OpencodeJson, &m, true, &["\"openhydra\"", "qwen3:8b"]);
        assert!(!o.contains("\"model\""), "the user's own default model isn't ours: {o}");
        let (m, _) = merge_pi_models_json(r#"{"providers":{"theirs":{"apiKey":"user-secret"}}}"#, base, &models, key).unwrap();
        check(Kind::PiModelsJson, &m, true, &["\"openhydra\""]);
        let (m, _) = merge_claude_settings(r#"{"env":{"OTHER_TOKEN":"user-secret"},"model":"theirs"}"#, "http://127.0.0.1:16527", key, &[]).unwrap();
        let c = check(Kind::ClaudeSettings, &m, false, &["ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY"]);
        assert!(!c.contains("OTHER_TOKEN") && !c.contains("\"model\""), "{c}");
        let (m, _) = merge_claude_settings("{}", "http://127.0.0.1:16527", key, &models).unwrap();
        check(Kind::ClaudeSettings, &m, true, &["\"model\": \"qwen3:8b\"", "ANTHROPIC_CUSTOM_MODEL_OPTION"]);
        let (m, _) = merge_continue_yaml("models:\n- name: theirs\n  apiKey: user-secret\n", base, &models, key).unwrap();
        check(Kind::ContinueYaml, &m, true, &["OpenHydra Auto", "OpenHydra: qwen3:8b"]);
        let (m, _) = merge_hermes_yaml("model:\n  provider: openrouter\nother:\n  api_key: user-secret\n", base, key).unwrap();
        check(Kind::HermesYaml, &m, false, &["base_url", "custom"]);
        let (m, _) = merge_codex_toml(
            "model = \"gpt-5\"\n[model_providers.theirs]\nexperimental_bearer_token = \"user-secret\"\n",
            base,
            &models,
            key,
            false,
        )
        .unwrap();
        let t = check(Kind::CodexToml, &m, true, &["model_provider = \"openhydra\"", "[model_providers.openhydra]", "base_url"]);
        assert!(t.parse::<toml_edit::DocumentMut>().is_ok(), "{t}");
        // The masked text keeps its layout: same lines, same widths in characters.
        let raw = ours_only(Kind::PiModelsJson, &merge_pi_models_json("", base, &[], key).unwrap().0, false).unwrap();
        let masked = mask_key(&raw, key);
        assert_eq!(raw.lines().map(|l| l.chars().count()).collect::<Vec<_>>(), masked.lines().map(|l| l.chars().count()).collect::<Vec<_>>());
        assert_eq!(mask_key("abc", ""), "abc");
    }

    /// The plan's last step masks the key, and a content it can't pick OpenHydra's part out of is an
    /// error, never the whole file (which may hold the user's other keys).
    #[test]
    fn a_plan_never_falls_back_to_the_whole_file() {
        let key = "ohk-secret123";
        let pv = |preview: String| ConnectPreview { key: "pi".into(), kind: "pi".into(), path: "/x/models.json".into(), action: "update".into(), preview, warning: None };
        let (m, _) = merge_pi_models_json(r#"{"providers":{"theirs":{"apiKey":"user-secret"}}}"#, "http://127.0.0.1:16527/v1", &[], key).unwrap();
        let plan = plan_of(Kind::PiModelsJson, pv(m), false, key).unwrap();
        assert!(!plan.content.contains(key) && !plan.content.contains("user-secret") && plan.content.contains("openhydra"), "{}", plan.content);
        // Not readable as OpenHydra's entry (here: no `providers.openhydra`): nothing of the file is shown.
        let theirs = r#"{"providers":{"theirs":{"apiKey":"user-secret"}}}"#.to_string();
        assert!(plan_of(Kind::PiModelsJson, pv(theirs), false, key).is_err());
    }

    /// Contract 6: every tool on the Connect screen that has a command to run says how to install it.
    #[test]
    fn install_hints_cover_the_runnable_tools() {
        for t in TOOLS.iter().filter(|t| !t.bins.is_empty()) {
            assert!(!install_hint(t.key).is_empty(), "{}", t.key);
        }
        assert_eq!(install_hint("continue"), "");
    }

    /// Surface classification the UI switcher depends on: OpenCode/Claude/Hermes are dual-surface,
    /// Pi/Continue single; model selector only on opencode/pi/continue; GUI-openable everywhere but Pi.
    #[test]
    fn surface_classification_matches_the_plan() {
        let by = |k| spec(k).unwrap();
        // dual-surface (2 surfaces, Terminal first)
        for k in ["opencode", "claude", "hermes"] {
            assert_eq!(by(k).surfaces.len(), 2, "{k} is dual-surface");
            assert_eq!(by(k).surfaces[0], Surface::Terminal, "{k} defaults to Terminal");
            assert!(by(k).has_terminal() && by(k).has_gui(), "{k} runs in terminal AND has a GUI");
        }
        // single-surface
        assert_eq!(by("pi").surfaces, &[Surface::Terminal]);
        assert_eq!(by("codex").surfaces, &[Surface::Terminal]);
        assert!(by("pi").has_terminal() && !by("pi").has_gui(), "pi is terminal-only, no GUI");
        assert_eq!(by("continue").surfaces, &[Surface::Editor]);
        assert!(!by("continue").has_terminal() && by("continue").has_gui(), "continue is editor-only");
        // model selector eligibility
        for k in ["opencode", "pi", "continue"] {
            assert!(by(k).declares_models && !by(k).single_model, "{k} declares several models");
        }
        for k in ["claude", "codex"] {
            assert!(by(k).declares_models && by(k).single_model, "{k} takes one model");
        }
        assert!(!by("hermes").declares_models, "hermes is single-endpoint — no model selector");
        // Natural verb: launch for terminal tools, connect for the editor-only one.
        for k in ["opencode", "claude", "hermes", "pi", "codex"] {
            assert_eq!(by(k).natural_verb(), "launch", "{k} is a terminal tool");
        }
        assert_eq!(by("continue").natural_verb(), "connect", "continue has no exec → connect");
    }

    /// Serializes every test that mutates the process-global `$HOME` (they'd otherwise race under
    /// parallel execution). Poison-tolerant: a panic in one test must not wedge the rest.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Sandbox `$HOME`, isolated per test-run, so the real-fs connect/disconnect tests never touch
    /// actual dotfiles. Returns the sandbox dir + the held env lock (keep both alive for the test).
    fn sandbox_home(tag: &str) -> (std::path::PathBuf, std::sync::MutexGuard<'static, ()>) {
        let guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("oh-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::env::set_var("HOME", &dir);
        std::env::set_var("XDG_CONFIG_HOME", dir.join(".config"));
        std::env::remove_var("CODEX_HOME");
        // Connecting Codex runs `codex`: a stand-in, never a real Codex installed here.
        #[cfg(unix)]
        fake_codex(&dir, true);
        (dir, guard)
    }

    #[test]
    fn connected_tools_with_an_old_key_are_rewritten_with_the_gateway_key() {
        let (sb, _lock) = sandbox_home("key-refresh");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let origin = "http://127.0.0.1:16527";
        // Connected by an older build (placeholder key), OpenCode with a declared model.
        let claude = config_path(Kind::ClaudeSettings).unwrap();
        std::fs::create_dir_all(claude.parent().unwrap()).unwrap();
        std::fs::write(&claude, merge_claude_settings(r#"{"theme":"dark"}"#, origin, "oh-local", &[]).unwrap().0).unwrap();
        let oc = config_path(Kind::OpencodeJson).unwrap();
        std::fs::create_dir_all(oc.parent().unwrap()).unwrap();
        std::fs::write(&oc, merge_opencode_json("", "http://127.0.0.1:16527/v1", &["qwen3-coder:30b".into()], "oh-local").unwrap().0).unwrap();
        assert!(is_connected("claude") && is_connected("opencode"));

        // No gateway key yet: tools keep the placeholder, nothing to refresh.
        assert!(refresh_keys(origin).is_empty());
        let key = gateway_key::load_or_create(&sb.join(".openhydra").join("gateway.key")).unwrap();
        assert!(needs_key_refresh("claude", &key) && needs_key_refresh("opencode", &key));
        let done = refresh_keys(origin);
        assert_eq!(done.len(), 2, "{:?}", done.iter().map(|(t, _)| t).collect::<Vec<_>>());
        assert!(done.iter().all(|(_, r)| r.is_ok()));
        let c: Value = serde_json::from_str(&std::fs::read_to_string(&claude).unwrap()).unwrap();
        assert_eq!(c["env"]["ANTHROPIC_API_KEY"], key.as_str());
        assert_eq!(c["theme"], "dark", "the user's own settings are kept");
        assert!(is_connected("claude"), "a generated key still reads as ours");
        assert_eq!(declared_models("opencode"), vec!["qwen3-coder:30b".to_string()], "declared models kept");
        assert!(std::fs::read_to_string(&oc).unwrap().contains(&key));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&claude).unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert!(refresh_keys(origin).is_empty(), "idempotent");
        // Disconnect still recognises a generated key as ours.
        disconnect("claude").unwrap();
        assert!(!is_connected("claude"));
        // A user's own proxy key is never treated as ours.
        std::fs::write(&claude, r#"{"env":{"ANTHROPIC_BASE_URL":"https://p.example","ANTHROPIC_API_KEY":"sk-user"}}"#).unwrap();
        assert!(!is_connected("claude") && !needs_key_refresh("claude", &key));
    }

    #[test]
    fn disconnect_restores_a_pristine_original_even_after_multiple_applies() {
        let (_sb, _lock) = sandbox_home("disc-restore");
        let origin = "http://127.0.0.1:16527";
        // A user's pre-existing opencode.json with their own settings.
        let path = config_path(Kind::OpencodeJson).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let original = "{\n  \"theme\": \"dark\",\n  \"model\": \"gpt-4o\"\n}\n";
        std::fs::write(&path, original).unwrap();

        assert!(!is_connected("opencode"), "not connected before apply");
        apply("opencode", origin).unwrap();
        // A second apply (e.g. re-connect with models) must NOT clobber the pristine backup.
        apply_with_models("opencode", origin, &["qwen3-coder:30b".to_string()]).unwrap();
        assert!(is_connected("opencode"), "connected after apply");

        let rep = disconnect("opencode").unwrap();
        assert_eq!(rep.action, "restored");
        assert!(!is_connected("opencode"), "disconnected");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original, "byte-identical original restored");
        assert!(!backup_path(&path).exists(), "backup cleaned up");
    }

    #[test]
    fn disconnect_removes_a_file_we_created_from_nothing() {
        let (_sb, _lock) = sandbox_home("disc-remove");
        let origin = "http://127.0.0.1:16527";
        let path = config_path(Kind::PiModelsJson).unwrap();
        assert!(!path.exists(), "no pi config to start");

        apply("pi", origin).unwrap();
        assert!(path.exists() && is_connected("pi"));

        let rep = disconnect("pi").unwrap();
        assert_eq!(rep.action, "removed");
        assert!(!path.exists(), "the file we created is gone");
        assert!(!is_connected("pi"));
    }

    #[test]
    fn disconnect_on_an_unconnected_tool_is_a_no_op() {
        let (_sb, _lock) = sandbox_home("disc-noop");
        let path = config_path(Kind::HermesYaml).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "model:\n  provider: someone-else\n").unwrap();
        let rep = disconnect("hermes").unwrap();
        assert_eq!(rep.action, "not-connected");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "model:\n  provider: someone-else\n", "untouched");
    }

    #[test]
    fn is_connected_tracks_apply_across_all_tools() {
        let (_sb, _lock) = sandbox_home("is-conn");
        let origin = "http://127.0.0.1:16527";
        for k in ["opencode", "claude", "continue", "hermes", "pi", "codex"] {
            assert!(!is_connected(k), "{k} starts unconnected");
            apply(k, origin).unwrap();
            assert!(is_connected(k), "{k} connected after apply");
            disconnect(k).unwrap();
            assert!(!is_connected(k), "{k} unconnected after disconnect");
        }
    }

    /// Finding 1 (data loss): a user pointing Claude Code at their OWN proxy (ANTHROPIC_BASE_URL set,
    /// but NOT our sentinel key) must NOT read as connected — and Disconnect must be a no-op that leaves
    /// their settings.json fully intact, never deleted.
    #[test]
    fn a_users_own_anthropic_base_url_is_not_us_and_disconnect_never_deletes_it() {
        let (_sb, _lock) = sandbox_home("claude-own-proxy");
        let path = config_path(Kind::ClaudeSettings).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let user = r#"{"env":{"ANTHROPIC_BASE_URL":"https://my-proxy.example","ANTHROPIC_API_KEY":"sk-user"},"theme":"dark"}"#;
        std::fs::write(&path, user).unwrap();
        assert!(!is_connected("claude"), "a foreign base URL is NOT an OpenHydra connection");
        let rep = disconnect("claude").unwrap();
        assert_eq!(rep.action, "not-connected");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), user, "the user's settings.json is untouched");
    }

    /// Audit 11 Nov, finding 9: the user edits the config after connecting. Disconnect must keep the
    /// edit (strip our block) rather than restore the backup taken before it.
    #[test]
    fn disconnect_keeps_edits_made_after_connecting() {
        let (_sb, _lock) = sandbox_home("edit-after");
        let origin = "http://127.0.0.1:16527";
        let path = config_path(Kind::OpencodeJson).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, r#"{"theme":"dark"}"#).unwrap();
        apply("opencode", origin).unwrap();
        assert!(backup_path(&path).exists() && written_mark_path(&path).exists());
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        v.as_object_mut().unwrap().insert("autoupdate".into(), json!(false));
        std::fs::write(&path, serde_json::to_string_pretty(&v).unwrap()).unwrap();

        let rep = disconnect("opencode").unwrap();
        assert_eq!(rep.action, "stripped");
        let after: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(after["autoupdate"], false, "the later edit is kept");
        assert_eq!(after["theme"], "dark", "the original content is kept");
        assert!(!is_connected("opencode"));
        assert!(!backup_path(&path).exists() && !written_mark_path(&path).exists(), "nothing left behind");
    }

    /// Review 11 Nov: an edit followed by a re-wire (`launch`, a key refresh, new models) must not
    /// let Disconnect restore the old backup; nor may a backup outlive the user removing our block.
    #[test]
    fn a_rewire_after_an_edit_never_brings_the_old_backup_back() {
        let (_sb, _lock) = sandbox_home("rewire-after-edit");
        let origin = "http://127.0.0.1:16527";
        let path = config_path(Kind::OpencodeJson).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, r#"{"theme":"dark"}"#).unwrap();
        apply("opencode", origin).unwrap();
        // A re-wire with nothing edited keeps the exact restore.
        apply_with_models("opencode", origin, &["qwen2.5:7b".into()]).unwrap();
        assert!(backup_path(&path).exists());
        // The user edits, then something re-wires.
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        v.as_object_mut().unwrap().insert("autoupdate".into(), json!(false));
        std::fs::write(&path, serde_json::to_string_pretty(&v).unwrap()).unwrap();
        apply_with_models("opencode", origin, &["qwen2.5:3b".into()]).unwrap();
        assert!(!backup_path(&path).exists(), "the backup no longer stands for the user's file");
        let rep = disconnect("opencode").unwrap();
        assert_eq!(rep.action, "stripped");
        let after: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!((after["autoupdate"].clone(), after["theme"].clone()), (json!(false), json!("dark")));

        // The user removes our block by hand, edits, and connects again: the new backup is that file.
        std::fs::write(&path, r#"{"theme":"light"}"#).unwrap();
        apply("opencode", origin).unwrap();
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        v.as_object_mut().unwrap().remove("provider");
        v.as_object_mut().unwrap().insert("share".into(), json!("manual"));
        std::fs::write(&path, serde_json::to_string(&v).unwrap()).unwrap();
        apply("opencode", origin).unwrap();
        assert_eq!(disconnect("opencode").unwrap().action, "restored");
        let after: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(after["share"], "manual", "restored to the file as it was before this connect");
        assert!(!is_connected("opencode"));
    }

    /// Finding 2: if we created the file and the user then added their OWN content, Disconnect strips
    /// only our block and KEEPS their content (never deletes the whole file).
    #[test]
    fn disconnect_strips_our_block_but_keeps_user_content_they_added() {
        let (_sb, _lock) = sandbox_home("strip-keep");
        let origin = "http://127.0.0.1:16527";
        let path = config_path(Kind::OpencodeJson).unwrap();
        apply("opencode", origin).unwrap(); // no file yet → we create it (no backup)
        // user augments the file we created with their own provider + a setting
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        v.as_object_mut().unwrap().insert("theme".into(), json!("gruvbox"));
        v["provider"].as_object_mut().unwrap().insert("mine".into(), json!({ "npm": "x" }));
        std::fs::write(&path, serde_json::to_string_pretty(&v).unwrap()).unwrap();

        let rep = disconnect("opencode").unwrap();
        assert_eq!(rep.action, "stripped");
        assert!(path.exists(), "file kept — it has user content");
        let after: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(after["provider"].get("openhydra").is_none(), "our provider stripped");
        assert!(after["provider"].get("mine").is_some(), "user's provider kept");
        assert_eq!(after["theme"], "gruvbox", "user's other keys kept");
        assert!(!is_connected("opencode"));
    }

    /// Finding 3: a Continue model merely NAMED like ours ("OpenHydra Local") is the user's own, not a
    /// connection — detection must use the precise predicate, not a bare prefix.
    #[test]
    fn a_user_continue_model_named_like_ours_is_not_a_connection() {
        let (_sb, _lock) = sandbox_home("cont-nameclash");
        let path = config_path(Kind::ContinueYaml).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let user = "name: me\nversion: 1.0.0\nmodels:\n- name: OpenHydra Local\n  provider: openai\n  model: x\n";
        std::fs::write(&path, user).unwrap();
        assert!(!is_connected("continue"), "'OpenHydra Local' is a user model, not us");
        assert_eq!(disconnect("continue").unwrap().action, "not-connected");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), user, "untouched");
    }

    /// Real file-write validation (`openhydra connect <tool>` / the desktop button → [`apply`]):
    /// drives the ACTUAL filesystem write/backup path against a sandbox `HOME`, without touching real
    /// dotfiles.
    #[test]
    fn apply_writes_backs_up_and_is_idempotent_on_the_real_fs() {
        // Redirect every tool's config root into an isolated sandbox (home() reads $HOME /
        // $XDG_CONFIG_HOME); the helper holds ENV_LOCK so this never races other HOME-mutating tests.
        let (sandbox, _lock) = sandbox_home("connect-test");
        let origin = "http://127.0.0.1:16527";

        // 1) Fresh create for every wired tool: file written to the real fs, no backup, block present.
        for key in ["opencode", "claude", "continue", "pi", "hermes"] {
            let rep = apply(key, origin).unwrap();
            assert_eq!(rep.action, "added", "{key}: first apply adds the block");
            assert!(rep.backup.is_none(), "{key}: a fresh create has nothing to back up");
            let written = std::fs::read_to_string(&rep.path).unwrap();
            assert!(written.contains("16527"), "{key}: written config points at the gateway");
        }

        // 2) Seed a REAL pre-existing user file → apply → the original is backed up verbatim and the
        //    user's own keys survive the merge (the non-clobber guarantee, on the real fs).
        let claude_path = sandbox.join(".claude/settings.json");
        let user_json = r#"{"model":"opus","permissions":{"allow":["Bash"]}}"#;
        std::fs::write(&claude_path, user_json).unwrap();
        let rep = apply("claude", origin).unwrap();
        let bak1 = rep.backup.expect("a non-empty existing file must be backed up");
        assert_eq!(std::fs::read_to_string(&bak1).unwrap(), user_json, "backup holds the ORIGINAL bytes");
        let merged: Value = serde_json::from_str(&std::fs::read_to_string(&claude_path).unwrap()).unwrap();
        assert_eq!(merged["model"], "opus", "user's model preserved");
        assert_eq!(merged["permissions"]["allow"][0], "Bash", "user's permissions preserved");
        assert_eq!(merged["env"]["ANTHROPIC_BASE_URL"], origin, "OpenHydra env block added");

        // 3) Idempotency + PRISTINE backup: a second apply → "updated", reports the SAME stable backup
        //    path (not a new numbered one), and that backup still holds the ORIGINAL user bytes — so a
        //    re-connect can never overwrite the pristine original that `disconnect` restores.
        let rep2 = apply("claude", origin).unwrap();
        assert_eq!(rep2.action, "updated", "second apply updates the existing block in place");
        let bak2 = rep2.backup.expect("the pristine backup is still reported");
        assert_eq!(bak2, bak1, "same stable pristine-backup path, not a fresh one");
        assert_eq!(std::fs::read_to_string(&bak2).unwrap(), user_json, "pristine backup still holds the ORIGINAL bytes");

        // 4) preview() reports an update without writing (the opencode file exists from step 1).
        assert_eq!(preview("opencode", origin).unwrap().action, "update");

        // 5) Hermes YAML comment-loss path (the exact defect the adversarial review caught): a user
        //    with a COMMENTED ~/.hermes/config.yaml must (a) get a warning from preview, (b) have the
        //    original (comment and all) backed up verbatim, (c) keep their other top-level keys, and
        //    (d) end up with the OpenHydra model block — even though serde_yaml drops the comment.
        let hermes_path = sandbox.join(".hermes/config.yaml");
        let commented = "# my hermes config — keep me\nmodel:\n  provider: openai\n  name: gpt-4\nkeep_this: 42\n";
        std::fs::write(&hermes_path, commented).unwrap();
        let pv = preview("hermes", origin).unwrap();
        assert_eq!(pv.action, "update", "hermes: existing file is an update");
        assert!(
            pv.warning.as_deref().is_some_and(|w| w.contains("reformatted")),
            "hermes: preview MUST warn about YAML comment loss (regression guard for the fixed bug)"
        );
        let rep = apply("hermes", origin).unwrap();
        let hbak = rep.backup.expect("hermes: commented config must be backed up");
        assert_eq!(std::fs::read_to_string(&hbak).unwrap(), commented, "hermes backup holds the ORIGINAL incl. comment");
        let hout = std::fs::read_to_string(&hermes_path).unwrap();
        assert!(!hout.contains("# my hermes config"), "hermes: serde_yaml drops the comment (why the warning exists)");
        assert!(hout.contains("keep_this"), "hermes: user's other top-level keys survive the merge");
        assert!(hout.contains("openhydra/auto") && hout.contains("16527"), "hermes: OpenHydra model block written");

        std::env::remove_var("HOME");
        std::env::remove_var("XDG_CONFIG_HOME");
        let _ = std::fs::remove_dir_all(&sandbox);
    }

    #[test]
    fn opencode_merge_adds_provider_and_default_model() {
        let (out, action) = merge_opencode_json("", "http://127.0.0.1:16527/v1", &[], "oh-local").unwrap();
        assert_eq!(action, "added");
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["provider"]["openhydra"]["npm"], "@ai-sdk/openai-compatible");
        assert_eq!(v["provider"]["openhydra"]["options"]["baseURL"], "http://127.0.0.1:16527/v1");
        // The id under the provider is BARE `auto` (OpenCode splits provider/model on `/`), and the
        // top-level ref is `openhydra/auto` — NOT the old double-scoped `openhydra/openhydra/auto`.
        assert!(v["provider"]["openhydra"]["models"].get("auto").is_some(), "provider model id is bare `auto`");
        assert!(v["provider"]["openhydra"]["models"].get("openhydra/auto").is_none(), "must NOT double-scope the id");
        assert_eq!(v["model"], "openhydra/auto");
    }

    #[test]
    fn opencode_merge_preserves_other_config_and_user_model() {
        let existing = r#"{ "theme": "dark", "model": "anthropic/claude", "provider": { "other": { "x": 1 } } }"#;
        let (out, action) = merge_opencode_json(existing, "http://h/v1", &[], "oh-local").unwrap();
        assert_eq!(action, "added"); // no prior openhydra provider
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["theme"], "dark"); // untouched
        assert_eq!(v["provider"]["other"]["x"], 1); // untouched
        assert_eq!(v["provider"]["openhydra"]["name"], "OpenHydra"); // added
        assert_eq!(v["model"], "anthropic/claude"); // user's model NOT overridden
        // Idempotent: a second run updates in place.
        let (out2, action2) = merge_opencode_json(&out, "http://h/v1", &[], "oh-local").unwrap();
        assert_eq!(action2, "updated");
        let v2: Value = serde_json::from_str(&out2).unwrap();
        assert_eq!(v2["provider"].as_object().unwrap().len(), 2); // other + openhydra, no dupes
    }

    #[test]
    fn opencode_migrates_our_stale_double_scoped_default_but_not_a_user_choice() {
        // A config left by an OLD OpenHydra connect (the buggy `openhydra/openhydra/auto`) must be
        // migrated to `openhydra/auto` — OpenCode couldn't resolve the old one → fell back to kimi.
        let stale = r#"{"model":"openhydra/openhydra/auto","provider":{"openhydra":{"models":{"openhydra/auto":{}}}}}"#;
        let (out, _) = merge_opencode_json(stale, "http://h/v1", &[], "oh-local").unwrap();
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["model"], "openhydra/auto", "stale double-scoped default is migrated");
        assert!(v["provider"]["openhydra"]["models"].get("auto").is_some());
        // A real user choice is preserved untouched.
        let user = r#"{"model":"anthropic/claude-sonnet","provider":{}}"#;
        let (out2, _) = merge_opencode_json(user, "http://h/v1", &[], "oh-local").unwrap();
        assert_eq!(serde_json::from_str::<Value>(&out2).unwrap()["model"], "anthropic/claude-sonnet");
    }

    #[test]
    fn declaring_specific_models_puts_them_in_the_picker() {
        let models = vec!["qwen3-coder:30b-a3b-q8_0".to_string()];
        // Pi: the id appears in the models array (so Pi's own /model picker + footer show it).
        let (pi, _) = merge_pi_models_json("", "http://h/v1", &models, "oh-local").unwrap();
        let pv: Value = serde_json::from_str(&pi).unwrap();
        let ids: Vec<_> = pv["providers"]["openhydra"]["models"].as_array().unwrap().iter()
            .map(|m| m["id"].as_str().unwrap()).collect();
        assert_eq!(ids, vec!["auto", "qwen3-coder:30b-a3b-q8_0"], "auto + the declared model");
        // OpenCode: the id becomes a key under the provider's `models` map.
        let (oc, _) = merge_opencode_json("", "http://h/v1", &models, "oh-local").unwrap();
        let ov: Value = serde_json::from_str(&oc).unwrap();
        assert!(ov["provider"]["openhydra"]["models"].get("qwen3-coder:30b-a3b-q8_0").is_some());
        assert!(ov["provider"]["openhydra"]["models"].get("auto").is_some());
        // Continue: a distinct-named entry per model (so its picker lists both).
        let (cn, _) = merge_continue_yaml("", "http://h/v1", &models, "oh-local").unwrap();
        let cv: serde_yaml::Value = serde_yaml::from_str(&cn).unwrap();
        let names: Vec<_> = cv["models"].as_sequence().unwrap().iter()
            .map(|m| m["name"].as_str().unwrap().to_string()).collect();
        assert!(names.contains(&"OpenHydra Auto".to_string()));
        assert!(names.contains(&"OpenHydra: qwen3-coder:30b-a3b-q8_0".to_string()));
    }

    #[test]
    fn continue_does_not_clobber_a_user_model_named_like_ours() {
        // A user's own model named "OpenHydra Local" must survive; only OUR entries (old exact
        // "OpenHydra", new "OpenHydra Auto", "OpenHydra: …") get replaced on re-run.
        let existing = "name: a\nversion: 1\nmodels:\n- name: OpenHydra Local\n  provider: openai\n  model: x\n- name: OpenHydra\n  provider: openai\n  model: old\n";
        let (out, _) = merge_continue_yaml(existing, "http://h/v1", &[], "oh-local").unwrap();
        let v: serde_yaml::Value = serde_yaml::from_str(&out).unwrap();
        let names: Vec<_> = v["models"].as_sequence().unwrap().iter()
            .map(|m| m["name"].as_str().unwrap().to_string()).collect();
        assert!(names.contains(&"OpenHydra Local".to_string()), "user's OpenHydra-Local model preserved");
        assert!(names.contains(&"OpenHydra Auto".to_string()), "our auto entry (re)added");
        assert_eq!(names.iter().filter(|n| n.as_str() == "OpenHydra").count(), 0, "old exact-OpenHydra entry migrated");
    }

    #[test]
    fn claude_merge_sets_env_block() {
        let (out, action) = merge_claude_settings(r#"{"model":"sonnet"}"#, "http://127.0.0.1:16527", "oh-local", &[]).unwrap();
        assert_eq!(action, "added");
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["model"], "sonnet"); // untouched
        assert_eq!(v["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:16527");
        assert_eq!(v["env"]["ANTHROPIC_API_KEY"], "oh-local");
        // Idempotent update.
        let (_out2, action2) = merge_claude_settings(&out, "http://127.0.0.1:16527", "oh-local", &[]).unwrap();
        assert_eq!(action2, "updated");
        // No ANTHROPIC_AUTH_TOKEN is added where the user had none...
        assert!(v["env"].get("ANTHROPIC_AUTH_TOKEN").is_none());
        // ...but one they had is replaced with our key, so Claude Code's Bearer header carries it.
        let (out3, _) = merge_claude_settings(r#"{"env":{"ANTHROPIC_AUTH_TOKEN":"tok-user"}}"#, "http://127.0.0.1:16527", "oh-k", &[]).unwrap();
        let v3: Value = serde_json::from_str(&out3).unwrap();
        assert_eq!(v3["env"]["ANTHROPIC_AUTH_TOKEN"], "oh-k");
    }

    fn read_json(path: &Path) -> Value {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    /// The user's own Claude Code endpoint, key and token, overwritten by Connect, come back on
    /// Disconnect even after the file was edited since (which drops the pristine backup), and after
    /// a re-connect of the edited file too.
    #[test]
    fn claude_values_we_replaced_come_back_after_the_file_is_edited() {
        let (_sb, _lock) = sandbox_home("claude-saved");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let origin = "http://127.0.0.1:16527";
        let path = config_path(Kind::ClaudeSettings).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let user_env = json!({
            "ANTHROPIC_BASE_URL": "https://my-proxy.example",
            "ANTHROPIC_API_KEY": "sk-user",
            "ANTHROPIC_AUTH_TOKEN": "tok-user",
        });
        for reconnect in [false, true] {
            std::fs::write(&path, json!({ "env": user_env, "theme": "dark" }).to_string()).unwrap();
            apply("claude", origin).unwrap();
            let c = read_json(&path);
            assert_eq!(c["env"]["ANTHROPIC_AUTH_TOKEN"], c["env"]["ANTHROPIC_API_KEY"], "the token is ours while connected");
            assert!(saved_values_path(&path).exists());
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(saved_values_path(&path)).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o600, "it holds the user's own key");
            }
            // The user (or Claude Code) edits the file after connecting.
            let mut edited = c.clone();
            edited["permissions"] = json!({ "allow": ["Bash(ls)"] });
            std::fs::write(&path, edited.to_string()).unwrap();
            if reconnect {
                apply("claude", origin).unwrap();
            }
            assert_eq!(disconnect("claude").unwrap().action, "stripped");
            let after = read_json(&path);
            assert_eq!(after["env"], user_env, "reconnect={reconnect}: the user's own values are back");
            assert_eq!(after["permissions"]["allow"][0], "Bash(ls)", "their edit is kept");
            assert_eq!(after["theme"], "dark");
            assert!(!saved_values_path(&path).exists(), "the record goes with the connection");
            assert!(!is_connected("claude"));
        }
    }

    /// A key the user set to a value of their own while connected is theirs: Disconnect leaves it.
    #[test]
    fn a_value_changed_while_connected_is_left_alone() {
        let (_sb, _lock) = sandbox_home("claude-changed");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let path = config_path(Kind::ClaudeSettings).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, r#"{"theme":"dark"}"#).unwrap();
        // Connected twice through different gateways: both URLs are known to be ours.
        apply("claude", "http://127.0.0.1:16527").unwrap();
        apply("claude", "http://10.0.0.5:16527").unwrap();
        let mut c = read_json(&path);
        c["env"]["ANTHROPIC_BASE_URL"] = json!("http://10.0.0.5:16527");
        c["env"]["ANTHROPIC_SMALL_FAST_MODEL"] = json!("haiku");
        std::fs::write(&path, c.to_string()).unwrap();
        disconnect("claude").unwrap();
        let after = read_json(&path);
        assert!(after["env"].get("ANTHROPIC_BASE_URL").is_none(), "a URL we wrote, from any gateway, goes");
        assert!(after["env"].get("ANTHROPIC_API_KEY").is_none());
        assert_eq!(after["env"]["ANTHROPIC_SMALL_FAST_MODEL"], "haiku");

        std::fs::write(&path, r#"{"theme":"dark"}"#).unwrap();
        apply("claude", "http://127.0.0.1:16527").unwrap();
        let mut c = read_json(&path);
        c["env"]["ANTHROPIC_BASE_URL"] = json!("https://mine.example");
        std::fs::write(&path, c.to_string()).unwrap();
        disconnect("claude").unwrap();
        let after = read_json(&path);
        assert_eq!(after["env"]["ANTHROPIC_BASE_URL"], "https://mine.example", "the user's own URL stays");
        assert!(after["env"].get("ANTHROPIC_API_KEY").is_none());
    }

    /// Connected by an older build (no record) while the user has an ANTHROPIC_AUTH_TOKEN: the key
    /// refresh overwrites the token, so it is saved then and comes back on Disconnect.
    #[test]
    fn a_token_overwritten_on_an_older_connection_is_saved_first() {
        let (sb, _lock) = sandbox_home("claude-legacy-token");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let origin = "http://127.0.0.1:16527";
        let path = config_path(Kind::ClaudeSettings).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let old = json!({ "env": {
            "ANTHROPIC_BASE_URL": origin, "ANTHROPIC_API_KEY": "oh-local", "ANTHROPIC_AUTH_TOKEN": "tok-user",
        }});
        std::fs::write(&path, old.to_string()).unwrap();
        assert!(is_connected("claude") && !saved_values_path(&path).exists());
        let key = gateway_key::load_or_create(&sb.join(".openhydra").join("gateway.key")).unwrap();
        assert_eq!(refresh_keys(origin).len(), 1);
        assert_eq!(read_json(&path)["env"]["ANTHROPIC_AUTH_TOKEN"], key.as_str());
        disconnect("claude").unwrap();
        assert_eq!(read_json(&path), json!({ "env": { "ANTHROPIC_AUTH_TOKEN": "tok-user" } }));
    }

    /// Hermes' active model is overwritten too: the user's own comes back after an edit.
    #[test]
    fn hermes_model_we_replaced_comes_back_after_the_file_is_edited() {
        let (_sb, _lock) = sandbox_home("hermes-saved");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let path = config_path(Kind::HermesYaml).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let original = "model:\n  provider: openrouter\n  base_url: https://openrouter.ai/api/v1\n  api_key: sk-or-user\n  name: qwen/qwen3-coder\n  temperature: 0.2\n";
        std::fs::write(&path, original).unwrap();
        apply("hermes", "http://127.0.0.1:16527").unwrap();
        let mut edited = std::fs::read_to_string(&path).unwrap();
        edited.push_str("display:\n  theme: dark\n");
        std::fs::write(&path, edited).unwrap();
        assert_eq!(disconnect("hermes").unwrap().action, "stripped");
        let after: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let want: serde_yaml::Value = serde_yaml::from_str(original).unwrap();
        assert_eq!(after["model"], want["model"], "the user's own model block is back");
        assert_eq!(after["display"]["theme"], "dark");
        assert!(!saved_values_path(&path).exists());
    }

    /// Round 2 (26 Nov): Hermes' `provider: custom` is ours only beside our base URL. With the
    /// user's own endpoint put back by hand, Disconnect leaves the provider that goes with it.
    #[test]
    fn hermes_provider_stays_with_the_users_own_endpoint() {
        let (_sb, _lock) = sandbox_home("hermes-provider");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let path = config_path(Kind::HermesYaml).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "model:\n  provider: openrouter\n  name: qwen/qwen3-coder\n").unwrap();
        apply("hermes", "http://127.0.0.1:16527").unwrap();
        let edited = std::fs::read_to_string(&path).unwrap().replace("http://127.0.0.1:16527/v1", "https://llm.mine.example/v1");
        std::fs::write(&path, edited).unwrap();
        assert!(is_connected("hermes"), "our key is still there");
        disconnect("hermes").unwrap();
        let after: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(after["model"]["base_url"], "https://llm.mine.example/v1");
        assert_eq!(after["model"]["provider"], "custom", "the provider their endpoint needs");
        assert_eq!(after["model"]["name"], "qwen/qwen3-coder");
    }

    /// Round 2: a key set with `OPENHYDRA_API_KEY` that equals the user's own is not ours without a
    /// record saying we wrote it: Disconnect never deletes it.
    #[test]
    fn a_gateway_key_equal_to_the_users_own_is_not_taken_for_ours() {
        let (_sb, _lock) = sandbox_home("claude-same-key");
        std::env::set_var("OPENHYDRA_API_KEY", "sk-user");
        let path = config_path(Kind::ClaudeSettings).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let user = r#"{"env":{"ANTHROPIC_BASE_URL":"https://my-proxy.example","ANTHROPIC_API_KEY":"sk-user"}}"#;
        std::fs::write(&path, user).unwrap();
        assert!(!is_connected("claude"));
        assert_eq!(disconnect("claude").unwrap().action, "not-connected");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), user);
        std::env::remove_var("OPENHYDRA_API_KEY");
    }

    /// Round 2: a connection an older build made (no record), whose key the user then changed, is
    /// still one: the next Connect doesn't save our gateway URL as the user's own, and Disconnect
    /// gives their proxy back from the old backup.
    #[test]
    fn an_old_connection_with_the_key_changed_still_gives_the_users_proxy_back() {
        let (_sb, _lock) = sandbox_home("claude-legacy-key");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let path = config_path(Kind::ClaudeSettings).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let original = r#"{"env":{"ANTHROPIC_BASE_URL":"https://my-proxy.example","ANTHROPIC_API_KEY":"sk-user"}}"#;
        std::fs::write(backup_path(&path), original).unwrap();
        std::fs::write(&path, r#"{"env":{"ANTHROPIC_BASE_URL":"http://127.0.0.1:16527","ANTHROPIC_API_KEY":"sk-new"}}"#).unwrap();
        assert!(is_connected("claude"), "our gateway URL on this machine");
        apply("claude", "http://127.0.0.1:16527").unwrap();
        disconnect("claude").unwrap();
        let after = read_json(&path);
        assert_eq!(after["env"]["ANTHROPIC_BASE_URL"], "https://my-proxy.example");
        assert_eq!(after["env"]["ANTHROPIC_API_KEY"], "sk-new", "the key they set since stays");
    }

    /// Round 2: a launch that keeps the model, on a Codex that now refuses the catalog, never leaves
    /// the config naming a catalog file it deleted (Codex won't start with one missing).
    #[cfg(unix)]
    #[test]
    fn a_kept_model_launch_never_leaves_a_missing_catalog_named() {
        let (sb, _lock) = sandbox_home("codex-keep-fallback");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let path = config_path(Kind::CodexToml).unwrap();
        let catalog = crate::codex_catalog::catalog_path(&path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, CODEX_USER).unwrap();
        fake_codex(&sb, true);
        apply_with_models("codex", "http://127.0.0.1:16527", &["qwen3-coder:30b".into()]).unwrap();
        assert!(catalog.exists());
        fake_codex(&sb, false);
        apply_native_keeping_model("codex", "http://127.0.0.1:16527").unwrap();
        let cfg = std::fs::read_to_string(&path).unwrap();
        assert_eq!(cfg.contains("openhydra-models.json"), catalog.exists(), "{cfg}");
        assert!(cfg.contains("model = \"qwen3-coder:30b\""), "the model is kept: {cfg}");
    }

    /// Round 2: a Codex that loads no config at all, catalog or not, isn't blamed on the catalog.
    #[cfg(unix)]
    #[test]
    fn a_codex_that_cannot_start_is_not_blamed_on_the_catalog() {
        let (sb, _lock) = sandbox_home("codex-broken");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let path = config_path(Kind::CodexToml).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, CODEX_USER).unwrap();
        fake_codex_broken(&sb);
        let rep = apply("codex", "http://127.0.0.1:16527").unwrap();
        assert!(rep.notes.iter().any(|n| n.contains("can't load its config, with or without") && n.contains("approval_policy") && !n.contains("couldn't load its config with")), "{:?}", rep.notes);
        assert!(!crate::codex_catalog::catalog_path(&path).exists());
        assert!(!std::fs::read_to_string(&path).unwrap().contains("openhydra-models.json"));
    }

    /// Round 2: settings the user added to our Codex provider survive a re-Connect.
    #[test]
    fn codex_provider_settings_of_the_users_survive_a_reconnect() {
        let (out, _) = merge_codex_toml(CODEX_USER, "http://127.0.0.1:16527/v1", &[], "oh-x", false).unwrap();
        let edited = out.replace("wire_api = \"responses\"", "wire_api = \"responses\"\nstream_idle_timeout_ms = 600000 # slow box");
        let (again, action) = merge_codex_toml(&edited, "http://127.0.0.1:16999/v1", &[], "oh-y", false).unwrap();
        assert_eq!(action, "updated");
        assert!(again.contains("stream_idle_timeout_ms = 600000 # slow box"), "{again}");
        assert!(again.contains("base_url = \"http://127.0.0.1:16999/v1\"") && again.contains("\"oh-y\""), "{again}");
    }

    /// 26 Nov: the startup key refresh re-wires only a config that still sends requests to us. A
    /// Codex the user took off us by hand, leaving only our catalog line, stays as they left it.
    #[test]
    fn the_key_refresh_leaves_a_tool_taken_off_us_alone() {
        let (_sb, _lock) = sandbox_home("refresh-left-alone");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let path = config_path(Kind::CodexToml).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let left = "model = \"gpt-5.5\"\nmodel_catalog_json = \"openhydra-models.json\"\n";
        std::fs::write(&path, left).unwrap();
        assert!(is_connected("codex"), "Disconnect can still take the catalog line out");
        assert!(!needs_key_refresh("codex", "oh-anything"));
        assert!(refresh_keys("http://127.0.0.1:16527").is_empty());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), left);
        // Still routed to us (provider present, old key): refreshed, as before.
        let (wired_cfg, _) = merge_codex_toml(CODEX_USER, "http://127.0.0.1:16527/v1", &[], "oh-local", false).unwrap();
        std::fs::write(&path, wired_cfg).unwrap();
        assert!(needs_key_refresh("codex", "oh-new-key"));
    }

    /// 26 Nov: a connection a released build made with a custom `OPENHYDRA_API_KEY` (no record)
    /// is undone whole: the key sent to our gateway is ours. With the old backup the user's own
    /// proxy and key come back; without one, ours is taken out.
    #[test]
    fn a_custom_gateway_key_sent_to_our_gateway_is_ours_without_a_record() {
        let (_sb, _lock) = sandbox_home("claude-legacy-custom");
        std::env::set_var("OPENHYDRA_API_KEY", "my-secret");
        let c = config_path(Kind::ClaudeSettings).unwrap();
        std::fs::create_dir_all(c.parent().unwrap()).unwrap();
        let ours = r#"{"env":{"ANTHROPIC_BASE_URL":"http://127.0.0.1:16527","ANTHROPIC_API_KEY":"my-secret"},"theme":"dark"}"#;
        std::fs::write(backup_path(&c), r#"{"env":{"ANTHROPIC_BASE_URL":"https://my-proxy.example","ANTHROPIC_API_KEY":"sk-user"}}"#).unwrap();
        std::fs::write(&c, ours).unwrap();
        assert_eq!(disconnect("claude").unwrap().action, "stripped");
        let after = read_json(&c);
        assert_eq!(after["env"]["ANTHROPIC_BASE_URL"], "https://my-proxy.example");
        assert_eq!(after["env"]["ANTHROPIC_API_KEY"], "sk-user", "the user's own key, not ours");
        assert_eq!(after["theme"], "dark");
        // No backup either: ours goes, the rest stays.
        std::fs::write(&c, ours).unwrap();
        disconnect("claude").unwrap();
        let after = read_json(&c);
        assert!(after.get("env").is_none(), "{after}");
        assert_eq!(after["theme"], "dark");
        std::env::remove_var("OPENHYDRA_API_KEY");
    }

    const CODEX_USER: &str = "# my codex settings\nmodel = \"gpt-5.5\" # the default\napproval_policy = \"on-request\"\n\n[model_providers.mine]\nname = \"Mine\"\nbase_url = \"https://llm.example/v1\"\n\n[profiles.fast]\nmodel = \"gpt-5.5-mini\"\n";

    /// A stand-in `codex` first on PATH: `debug models` prints the catalog the config names (what
    /// Codex lists once it accepts one), or fails as Codex does on a catalog it can't parse.
    #[cfg(unix)]
    fn fake_codex(dir: &Path, accepts: bool) {
        let body = if accepts {
            "#!/bin/sh\ngrep -q '^model_catalog_json = \"openhydra-models.json\"' \"$CODEX_HOME/config.toml\" || exit 3\ncat \"$CODEX_HOME/openhydra-models.json\"\n"
        } else {
            // Refuses our catalog; loads the config without it.
            "#!/bin/sh\nif grep -q '^model_catalog_json = \"openhydra-models.json\"' \"$CODEX_HOME/config.toml\"; then\n  echo 'Error: failed to parse model_catalog_json: missing field `slug`.' >&2\n  exit 1\nfi\necho '{\"models\":[]}'\n"
        };
        fake_codex_script(dir, body);
    }

    /// A stand-in `codex` that won't load any config (a setting of the user's it rejects).
    #[cfg(unix)]
    fn fake_codex_broken(dir: &Path) {
        fake_codex_script(dir, "#!/bin/sh\necho 'Error: unknown variant `bogus` for key `approval_policy`.' >&2\nexit 1\n");
    }

    #[cfg(unix)]
    fn fake_codex_script(dir: &Path, body: &str) {
        use std::os::unix::fs::PermissionsExt;
        let bin = dir.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let f = bin.join("codex");
        std::fs::write(&f, body).unwrap();
        std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o755)).unwrap();
        let path = std::env::var("PATH").unwrap_or_default();
        // Without an earlier test's stand-in (they all live in sandboxes under the temp dir).
        let tmp = std::env::temp_dir().join("oh-");
        let tmp = tmp.to_string_lossy();
        let rest: Vec<&str> = path.split(':').filter(|p| !p.starts_with(tmp.as_ref())).collect();
        std::env::set_var("PATH", format!("{}:{}", bin.display(), rest.join(":")));
    }

    /// Review 26 Nov, data loss 1 (Hermes): the user changes only our model name; Disconnect must
    /// still give back their provider, URL and key (it said "not connected" and left ours), and a
    /// later Connect must not save our leftovers as theirs.
    #[test]
    fn hermes_with_only_the_marker_changed_still_comes_back() {
        let (_sb, _lock) = sandbox_home("hermes-marker");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let path = config_path(Kind::HermesYaml).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let user = "model:\n  provider: openrouter\n  base_url: https://openrouter.ai/api/v1\n  api_key: sk-or-user\n  name: qwen/qwen3-coder\n";
        std::fs::write(&path, user).unwrap();
        apply("hermes", "http://127.0.0.1:16999").unwrap();
        let changed = std::fs::read_to_string(&path).unwrap().replace("name: openhydra/auto", "name: qwen3-coder:30b");
        std::fs::write(&path, &changed).unwrap();
        assert!(is_connected("hermes"), "our provider, URL and key are still there");
        // A re-connect in between must keep the record, not take our values for the user's.
        apply("hermes", "http://127.0.0.1:16999").unwrap();
        std::fs::write(&path, std::fs::read_to_string(&path).unwrap().replace("name: openhydra/auto", "name: qwen3-coder:30b")).unwrap();
        assert_ne!(disconnect("hermes").unwrap().action, "not-connected");
        let after: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(after["model"]["provider"], "openrouter");
        assert_eq!(after["model"]["base_url"], "https://openrouter.ai/api/v1");
        assert_eq!(after["model"]["api_key"], "sk-or-user");
        assert_eq!(after["model"]["name"], "qwen3-coder:30b", "the name the user set is theirs");
    }

    /// Review 26 Nov, data loss 1 (Claude Code): the user puts their own key back by hand; the rest
    /// of our wiring still comes off, and their proxy and model come back.
    #[test]
    fn claude_with_the_users_key_put_back_is_still_undone() {
        let (_sb, _lock) = sandbox_home("claude-marker");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let path = config_path(Kind::ClaudeSettings).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, r#"{"env":{"ANTHROPIC_BASE_URL":"https://my-proxy.example","ANTHROPIC_API_KEY":"sk-user"},"model":"opus"}"#).unwrap();
        apply_with_models("claude", "http://127.0.0.1:16999", &["qwen3-coder:30b".into()]).unwrap();
        let mut c = read_json(&path);
        c["env"]["ANTHROPIC_API_KEY"] = json!("sk-user");
        std::fs::write(&path, c.to_string()).unwrap();
        assert!(is_connected("claude"));
        apply("claude", "http://127.0.0.1:16999").unwrap(); // a re-connect (or launch) in between
        let mut c = read_json(&path);
        c["permissions"] = json!({ "allow": ["Bash(ls)"] });
        std::fs::write(&path, c.to_string()).unwrap();
        disconnect("claude").unwrap();
        let after = read_json(&path);
        assert_eq!(after["env"]["ANTHROPIC_BASE_URL"], "https://my-proxy.example");
        assert_eq!(after["env"]["ANTHROPIC_API_KEY"], "sk-user");
        assert_eq!(after["model"], "opus");
        assert!(after["env"].get("ANTHROPIC_CUSTOM_MODEL_OPTION").is_none());
        assert_eq!(after["permissions"]["allow"][0], "Bash(ls)");
    }

    /// Review 26 Nov, data loss 2: a connection 0.3.25 made (no record; the user's key and proxy
    /// only in the `.bak`), then the file edited. The key refresh at app start and Disconnect must
    /// not drop the backup without saving what it holds.
    #[test]
    fn an_older_connections_backup_is_saved_before_it_goes() {
        let (sb, _lock) = sandbox_home("claude-legacy-bak");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let path = config_path(Kind::ClaudeSettings).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let original = r#"{"env":{"ANTHROPIC_BASE_URL":"https://my-proxy.example","ANTHROPIC_API_KEY":"sk-user"},"theme":"dark"}"#;
        let wired = r#"{"env":{"ANTHROPIC_BASE_URL":"http://127.0.0.1:16527","ANTHROPIC_API_KEY":"oh-local"},"theme":"dark"}"#;
        std::fs::write(backup_path(&path), original).unwrap();
        std::fs::write(written_mark_path(&path), content_digest(wired)).unwrap();
        // Claude Code edited it since.
        std::fs::write(&path, r#"{"env":{"ANTHROPIC_BASE_URL":"http://127.0.0.1:16527","ANTHROPIC_API_KEY":"oh-local"},"theme":"dark","permissions":{}}"#).unwrap();
        assert!(!saved_values_path(&path).exists());
        let key = gateway_key::load_or_create(&sb.join(".openhydra").join("gateway.key")).unwrap();
        assert_eq!(refresh_keys("http://127.0.0.1:16527").len(), 1, "the refresh at app start");
        assert!(!backup_path(&path).exists(), "stale, so dropped");
        assert!(read_json(&path)["env"]["ANTHROPIC_API_KEY"] == key.as_str());
        assert_eq!(disconnect("claude").unwrap().action, "stripped");
        let after = read_json(&path);
        assert_eq!(after["env"]["ANTHROPIC_API_KEY"], "sk-user", "from the old backup");
        assert_eq!(after["env"]["ANTHROPIC_BASE_URL"], "https://my-proxy.example");
        assert!(after.get("permissions").is_some());
    }

    /// Review 26 Nov, data loss 3: with a custom OPENHYDRA_API_KEY, Claude Code read as never
    /// connected, so it could not be disconnected.
    #[test]
    fn a_custom_gateway_key_is_ours() {
        let (_sb, _lock) = sandbox_home("claude-custom-key");
        std::env::set_var("OPENHYDRA_API_KEY", "my-gateway-secret");
        let path = config_path(Kind::ClaudeSettings).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, r#"{"env":{"ANTHROPIC_BASE_URL":"https://my-proxy.example","ANTHROPIC_API_KEY":"sk-user"}}"#).unwrap();
        apply("claude", "http://127.0.0.1:16999").unwrap();
        apply_with_models("claude", "http://127.0.0.1:16999", &["qwen3-coder:30b".into()]).unwrap();
        assert!(is_connected("claude"));
        assert_ne!(disconnect("claude").unwrap().action, "not-connected");
        let after = read_json(&path);
        assert_eq!(after["env"]["ANTHROPIC_API_KEY"], "sk-user");
        assert_eq!(after["env"]["ANTHROPIC_BASE_URL"], "https://my-proxy.example");
        assert!(after.get("model").is_none());
        std::env::remove_var("OPENHYDRA_API_KEY");
    }

    /// Review 26 Nov: the record (it can hold the user's own key) is never readable by others.
    #[cfg(unix)]
    #[test]
    fn the_record_is_private_from_the_start() {
        use std::os::unix::fs::PermissionsExt;
        let (sb, _lock) = sandbox_home("private-write");
        let f = sb.join("x.json");
        write_private(&f, "secret").unwrap();
        assert_eq!(std::fs::metadata(&f).unwrap().permissions().mode() & 0o777, 0o600);
        std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o644)).unwrap();
        write_private(&f, "again").unwrap();
        assert_eq!(std::fs::metadata(&f).unwrap().permissions().mode() & 0o777, 0o600, "an existing file is tightened");
    }

    /// Codex gets OpenHydra's model catalog when the Codex here accepts it; the user's own
    /// `model_catalog_json` comes back on Disconnect (after an edit too) and our file goes; a
    /// catalog Codex refuses is taken straight back out, leaving Codex connected without it.
    #[cfg(unix)]
    #[test]
    fn codex_gets_a_model_catalog_only_when_codex_accepts_it() {
        let (sb, _lock) = sandbox_home("codex-catalog");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let path = config_path(Kind::CodexToml).unwrap();
        let catalog = crate::codex_catalog::catalog_path(&path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let user = format!("model_catalog_json = \"mine.json\"\n{CODEX_USER}");
        std::fs::write(&path, &user).unwrap();

        fake_codex(&sb, true);
        let rep = apply_with_models("codex", "http://127.0.0.1:16527", &["qwen3-coder:30b".into()]).unwrap();
        assert!(rep.notes.is_empty(), "{:?}", rep.notes);
        let cfg = std::fs::read_to_string(&path).unwrap();
        assert!(cfg.contains("model_catalog_json = \"openhydra-models.json\"\n"), "{cfg}");
        let cat: Value = serde_json::from_str(&std::fs::read_to_string(&catalog).unwrap()).unwrap();
        let slugs: Vec<&str> = cat["models"].as_array().unwrap().iter().map(|m| m["slug"].as_str().unwrap()).collect();
        assert_eq!(slugs, ["openhydra/auto", "qwen3-coder:30b"]);

        // An edit of the user's since: Disconnect strips, and still gives their catalog back.
        std::fs::write(&path, format!("{cfg}\n[tui]\nnotifications = true\n")).unwrap();
        assert_eq!(disconnect("codex").unwrap().action, "stripped");
        let after = std::fs::read_to_string(&path).unwrap();
        assert!(after.contains("model_catalog_json = \"mine.json\"\n") && after.contains("model = \"gpt-5.5\""), "{after}");
        assert!(after.contains("notifications = true"));
        assert!(!catalog.exists(), "our catalog is gone with the connection");

        // A Codex that refuses the catalog: connected anyway, without it, and told why.
        std::fs::write(&path, &user).unwrap();
        fake_codex(&sb, false);
        let rep = apply("codex", "http://127.0.0.1:16527").unwrap();
        assert!(rep.notes.iter().any(|n| n.contains("couldn't load its config with OpenHydra's model catalog")), "{:?}", rep.notes);
        assert!(rep.notes.iter().all(|n| !n.contains("..")), "{:?}", rep.notes);
        let cfg = std::fs::read_to_string(&path).unwrap();
        assert!(cfg.contains("model_catalog_json = \"mine.json\"\n") && cfg.contains("[model_providers.openhydra]"), "{cfg}");
        assert!(!catalog.exists());
        assert!(is_connected("codex"));
        disconnect("codex").unwrap();
        assert!(std::fs::read_to_string(&path).unwrap().contains("model_catalog_json = \"mine.json\"\n"));

        // Review 26 Nov: the user takes our provider out by hand but keeps the catalog named. Our
        // catalog setting is still a connection (round 2): Disconnect takes it out, and only then
        // the file. Never a config naming a catalog that's gone, which Codex won't start with.
        fake_codex(&sb, true);
        apply("codex", "http://127.0.0.1:16527").unwrap();
        assert!(catalog.exists());
        let mut d = codex_doc(&std::fs::read_to_string(&path).unwrap()).unwrap();
        d.remove_provider();
        d.set_top("model_provider", None).unwrap();
        d.set_top("model", Some(&json!("gpt-5.5"))).unwrap();
        std::fs::write(&path, d.render()).unwrap();
        let _ = std::fs::remove_file(saved_values_path(&path));
        assert!(is_connected("codex"));
        assert_eq!(disconnect("codex").unwrap().action, "stripped");
        let after = std::fs::read_to_string(&path).unwrap();
        assert!(!after.contains("openhydra-models.json") && after.contains("model = \"gpt-5.5\""), "{after}");
        assert!(!catalog.exists(), "no longer named, so removed");

        // A config that won't parse: Disconnect says so, and the record of the user's values stays.
        fake_codex(&sb, true);
        std::fs::write(&path, &user).unwrap();
        apply("codex", "http://127.0.0.1:16527").unwrap();
        let good = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, format!("{good}\nmodel = [unclosed\n")).unwrap();
        assert!(disconnect("codex").is_err());
        assert!(saved_values_path(&path).exists(), "kept for when the file is fixed");
        assert!(catalog.exists(), "an unreadable config may still name it");
        std::fs::write(&path, &good).unwrap();
        disconnect("codex").unwrap();
        assert!(std::fs::read_to_string(&path).unwrap().contains("model_catalog_json = \"mine.json\"\n"));
    }

    #[test]
    fn codex_merge_adds_our_provider_and_keeps_the_rest_as_written() {
        let (out, action) = merge_codex_toml(CODEX_USER, "http://127.0.0.1:16527/v1", &[], "oh-k", false).unwrap();
        assert_eq!(action, "added");
        let d = codex_doc(&out).unwrap();
        assert_eq!(d.top("model_provider"), Some(json!("openhydra")));
        assert_eq!(d.top("model"), Some(json!("openhydra/auto")));
        assert_eq!(d.doc["model_providers"]["openhydra"]["base_url"].as_str(), Some("http://127.0.0.1:16527/v1"));
        assert_eq!(d.doc["model_providers"]["openhydra"]["wire_api"].as_str(), Some("responses"));
        assert_eq!(d.doc["model_providers"]["mine"]["base_url"].as_str(), Some("https://llm.example/v1"), "theirs is kept");
        assert!(out.starts_with("# my codex settings\nmodel = \"openhydra/auto\" # the default\n"), "comment and its place kept: {out}");
        assert!(out.contains("[profiles.fast]\nmodel = \"gpt-5.5-mini\""));
        // Idempotent; a declared model is the one selected; the table is replaced, never doubled.
        let (again, action) = merge_codex_toml(&out, "http://127.0.0.1:16600/v1", &["qwen3-coder:30b".into()], "oh-k2", false).unwrap();
        assert_eq!(action, "updated");
        assert_eq!(again.matches("[model_providers.openhydra]").count(), 1);
        let d = codex_doc(&again).unwrap();
        assert_eq!(d.top("model"), Some(json!("qwen3-coder:30b")));
        assert_eq!(d.doc["model_providers"]["openhydra"]["experimental_bearer_token"].as_str(), Some("oh-k2"));
        assert!(!again.contains("\"oh-k\""), "the old key is gone");
        // From nothing.
        let (fresh, _) = merge_codex_toml("", "http://127.0.0.1:16527/v1", &[], "k", false).unwrap();
        let d = codex_doc(&fresh).unwrap();
        assert_eq!((d.top("model_provider"), d.has_provider()), (Some(json!("openhydra")), true), "{fresh}");
    }

    /// Review 26 Nov: legal configs the old line editor broke (each reproduced with Codex 0.172).
    /// Every one must stay valid TOML, route Codex to us, and come back as the user's on strip.
    #[test]
    fn codex_configs_the_old_editor_broke_stay_valid_and_come_back() {
        let cases: &[(&str, &str)] = &[
            ("bom", "\u{feff}model = \"gpt-5\"\n"),
            ("quoted key", "'model' = \"gpt-5\"\n"),
            ("inline providers", "model = \"gpt-5\"\nmodel_providers = { ollama2 = { name = \"O\", base_url = \"http://x/v1\" } }\n"),
            ("dotted providers", "model = \"gpt-5\"\nmodel_providers.ollama2.base_url = \"http://x/v1\"\n"),
            ("trust tables", "model = \"gpt-5\"\n\n[projects.\"/Users/me/Drafts, old\"]\ntrust_level = \"trusted\"\n\n[projects.\"/Users/me/C#/app\"]\ntrust_level = \"trusted\"\n"),
            ("multi-line prompt", "model = \"gpt-5\"\ndeveloper_instructions = \"\"\"\n[IMPORTANT]\nmodel = do not mention\n\"\"\"\n[tui]\nnotifications = true\n"),
            ("crlf + comment", "model = \"gpt-5\" # my default, keep it\r\n[tui]\r\nnotifications = true\r\n"),
        ];
        for (name, user) in cases {
            let (out, _) = merge_codex_toml(user, "http://127.0.0.1:16527/v1", &[], "oh-k", true).unwrap();
            let d = codex_doc(&out).unwrap_or_else(|e| panic!("{name}: not valid TOML after connect: {e}\n{out}"));
            assert_eq!(d.top("model_provider"), Some(json!("openhydra")), "{name}: {out}");
            assert_eq!(d.top("model_catalog_json"), Some(json!("openhydra-models.json")), "{name}");
            assert!(d.has_provider(), "{name}");
            // Nothing of theirs is lost or moved into a string.
            let theirs = codex_doc(user).unwrap();
            for (k, v) in theirs.doc.iter() {
                if k == "model" {
                    continue;
                }
                assert_eq!(d.doc.get(k).map(|i| i.to_string().trim().to_string()).is_some(), true, "{name}: {k} kept");
                if k != "model_providers" {
                    assert_eq!(d.doc[k].to_string(), v.to_string(), "{name}: {k} unchanged");
                }
            }
            // Strip with the record Connect would have made: the user's file again, semantically.
            let state = SavedValues {
                saved: serde_json::Map::from_iter([(record_key("", "model"), json!("gpt-5"))]),
                written: [
                    (record_key("", "model"), vec![json!("openhydra/auto")]),
                    (record_key("", "model_provider"), vec![json!("openhydra")]),
                    (record_key("", "model_catalog_json"), vec![json!("openhydra-models.json")]),
                ]
                .into_iter()
                .collect(),
            };
            let back = strip_openhydra_block(Kind::CodexToml, &out, Some(&state)).unwrap();
            let b = codex_doc(&back).unwrap_or_else(|e| panic!("{name}: invalid after strip: {e}"));
            assert_eq!(b.top("model"), Some(json!("gpt-5")), "{name}: {back}");
            assert!(!b.has_provider() && b.top("model_provider").is_none() && b.top("model_catalog_json").is_none(), "{name}: {back}");
            assert_eq!(b.doc.to_string().replace("\r\n", "\n").trim(), theirs.doc.to_string().replace("\r\n", "\n").trim(), "{name}: the user's file again");
            assert_eq!(back.starts_with('\u{feff}'), user.starts_with('\u{feff}'), "{name}: BOM kept as found");
            assert_eq!(back.contains("\r\n"), user.contains("\r\n"), "{name}: line ends kept as found");
        }
    }

    /// Codex: the user's own provider and model come back on Disconnect, after an edit too.
    #[test]
    fn codex_connect_and_disconnect_give_the_users_settings_back() {
        let (sb, _lock) = sandbox_home("codex");
        std::env::remove_var("OPENHYDRA_API_KEY");
        // `$CODEX_HOME` is honoured.
        let home = sb.join("codex-home");
        std::env::set_var("CODEX_HOME", &home);
        let path = config_path(Kind::CodexToml).unwrap();
        assert_eq!(path, home.join("config.toml"));
        std::fs::create_dir_all(&home).unwrap();
        let user = CODEX_USER.replace("model = \"gpt-5.5\" # the default\n", "model = \"gpt-5.5\" # the default\nmodel_provider = \"mine\"\n");
        std::fs::write(&path, &user).unwrap();
        assert!(!is_connected("codex"));
        apply_with_models("codex", "http://127.0.0.1:16527", &["qwen3-coder:30b".into()]).unwrap();
        assert!(is_connected("codex"));
        assert_eq!(declared_models("codex"), vec!["qwen3-coder:30b".to_string()]);
        // Untouched since: the original bytes come back.
        assert_eq!(disconnect("codex").unwrap().action, "restored");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), user);

        // Edited after connecting: our table and values go, theirs come back, their edit stays.
        apply("codex", "http://127.0.0.1:16527").unwrap();
        let mut edited = std::fs::read_to_string(&path).unwrap();
        edited.push_str("\n[tui]\nnotifications = true\n");
        std::fs::write(&path, &edited).unwrap();
        assert_eq!(disconnect("codex").unwrap().action, "stripped");
        let after = std::fs::read_to_string(&path).unwrap();
        let d = codex_doc(&after).unwrap();
        assert_eq!(d.top("model_provider"), Some(json!("mine")));
        assert_eq!(d.top("model"), Some(json!("gpt-5.5")));
        assert!(!after.contains("openhydra"), "{after}");
        assert!(after.contains("# my codex settings") && after.contains("[profiles.fast]") && after.contains("notifications = true"));
        assert!(!saved_values_path(&path).exists());

        // A file we created from nothing is removed.
        std::fs::remove_file(&path).unwrap();
        apply("codex", "http://127.0.0.1:16527").unwrap();
        assert_eq!(disconnect("codex").unwrap().action, "removed");
        assert!(!path.exists());
        std::env::remove_var("CODEX_HOME");
    }

    /// Claude Code with a declared model: `model` + the `/model` entry are set, a re-connect with
    /// none gives the user's own `model` back, and so does Disconnect.
    #[test]
    fn claude_takes_one_declared_model_and_gives_the_users_back() {
        let (_sb, _lock) = sandbox_home("claude-model");
        std::env::remove_var("OPENHYDRA_API_KEY");
        let path = config_path(Kind::ClaudeSettings).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, r#"{"model":"sonnet","theme":"dark"}"#).unwrap();
        apply_with_models("claude", "http://127.0.0.1:16527", &["qwen3-coder:30b".into(), "other".into()]).unwrap();
        let c = read_json(&path);
        assert_eq!(c["model"], "qwen3-coder:30b", "the first declared model");
        assert_eq!(c["env"]["ANTHROPIC_CUSTOM_MODEL_OPTION"], "qwen3-coder:30b");
        assert_eq!(c["env"]["ANTHROPIC_CUSTOM_MODEL_OPTION_NAME"], "qwen3-coder:30b (OpenHydra)");
        assert_eq!(declared_models("claude"), vec!["qwen3-coder:30b".to_string()]);
        // Re-connect with no model (e.g. launch with auto): the user's own `model` is back.
        apply("claude", "http://127.0.0.1:16527").unwrap();
        let c = read_json(&path);
        assert_eq!(c["model"], "sonnet");
        assert!(c["env"].get("ANTHROPIC_CUSTOM_MODEL_OPTION").is_none());
        assert!(declared_models("claude").is_empty(), "the user's model isn't a declared one");
        // A model the user picks while connected is theirs: kept by Disconnect.
        apply_with_models("claude", "http://127.0.0.1:16527", &["qwen3-coder:30b".into()]).unwrap();
        let mut c = read_json(&path);
        c["model"] = json!("opus");
        std::fs::write(&path, c.to_string()).unwrap();
        // Our `/model` list entry is still declared (review 26 Nov: it was lost on the next launch).
        assert_eq!(declared_models("claude"), vec!["qwen3-coder:30b".to_string()]);
        // `launch claude` with no --model: endpoint and key refreshed, the pick and the entry kept.
        apply_native_keeping_model("claude", "http://127.0.0.1:16600").unwrap();
        let c = read_json(&path);
        assert_eq!(c["model"], "opus", "the user's pick stays");
        assert_eq!(c["env"]["ANTHROPIC_CUSTOM_MODEL_OPTION"], "qwen3-coder:30b");
        assert_eq!(c["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:16600", "the endpoint is refreshed");
        disconnect("claude").unwrap();
        let after = read_json(&path);
        assert_eq!(after["model"], "opus");
        assert_eq!(after["theme"], "dark");
        assert!(after.get("env").is_none(), "{after}");
    }

    /// The pristine-backup path (file untouched since we wrote it) also drops the record.
    #[test]
    fn restoring_the_backup_drops_the_record_too() {
        let (_sb, _lock) = sandbox_home("claude-restore-record");
        let path = config_path(Kind::ClaudeSettings).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let user = r#"{"env":{"ANTHROPIC_API_KEY":"sk-user"}}"#;
        std::fs::write(&path, user).unwrap();
        apply("claude", "http://127.0.0.1:16527").unwrap();
        assert!(saved_values_path(&path).exists());
        assert_eq!(disconnect("claude").unwrap().action, "restored");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), user);
        assert!(!saved_values_path(&path).exists());
    }

    #[test]
    fn continue_merge_appends_and_is_idempotent() {
        let existing = "name: my-assistant\nmodels:\n  - name: Local\n    provider: ollama\n    model: llama3\n";
        let (out, action) = merge_continue_yaml(existing, "http://127.0.0.1:16527/v1", &[], "oh-local").unwrap();
        assert_eq!(action, "added");
        let v: serde_yaml::Value = serde_yaml::from_str(&out).unwrap();
        let models = v["models"].as_sequence().unwrap();
        assert_eq!(models.len(), 2); // Local + OpenHydra
        assert_eq!(v["name"].as_str(), Some("my-assistant")); // top-level untouched (not clobbered)
        let oh = models.iter().find(|m| m["name"].as_str() == Some("OpenHydra Auto")).unwrap();
        assert_eq!(oh["apiBase"].as_str(), Some("http://127.0.0.1:16527/v1"));
        assert_eq!(oh["model"].as_str(), Some("openhydra/auto"));
        // Re-run replaces, doesn't duplicate.
        let (out2, action2) = merge_continue_yaml(&out, "http://127.0.0.1:16527/v1", &[], "oh-local").unwrap();
        assert_eq!(action2, "updated");
        let v2: serde_yaml::Value = serde_yaml::from_str(&out2).unwrap();
        assert_eq!(v2["models"].as_sequence().unwrap().len(), 2); // still 2, no dupe
    }

    #[test]
    fn continue_merge_from_empty_creates_models_list() {
        let (out, action) = merge_continue_yaml("", "http://h/v1", &[], "oh-local").unwrap();
        assert_eq!(action, "added");
        let v: serde_yaml::Value = serde_yaml::from_str(&out).unwrap();
        assert_eq!(v["models"].as_sequence().unwrap().len(), 1);
        // Continue's schema requires top-level name+version; a fresh create MUST include them or the
        // Continue CLI/extension rejects the file ("name: Required, version: Required"). Regression guard.
        assert_eq!(v["name"].as_str(), Some("OpenHydra"), "fresh Continue config needs a top-level name");
        assert!(v["version"].as_str().is_some(), "fresh Continue config needs a top-level version");
    }

    #[test]
    fn base_url_shape_per_tool() {
        assert_eq!(base_for(Kind::OpencodeJson, "http://127.0.0.1:16527"), "http://127.0.0.1:16527/v1");
        assert_eq!(base_for(Kind::ContinueYaml, "http://127.0.0.1:16527"), "http://127.0.0.1:16527/v1");
        // Claude Code appends /v1/messages itself → bare origin.
        assert_eq!(base_for(Kind::ClaudeSettings, "http://127.0.0.1:16527"), "http://127.0.0.1:16527");
        // Hermes + Pi are OpenAI-compatible → /v1.
        assert_eq!(base_for(Kind::HermesYaml, "http://127.0.0.1:16527"), "http://127.0.0.1:16527/v1");
        assert_eq!(base_for(Kind::PiModelsJson, "http://127.0.0.1:16527"), "http://127.0.0.1:16527/v1");
    }

    #[test]
    fn hermes_merge_sets_custom_model_block() {
        let (out, action) = merge_hermes_yaml("", "http://127.0.0.1:16527/v1", "oh-local").unwrap();
        assert_eq!(action, "added");
        let v: serde_yaml::Value = serde_yaml::from_str(&out).unwrap();
        assert_eq!(v["model"]["provider"].as_str(), Some("custom"));
        assert_eq!(v["model"]["base_url"].as_str(), Some("http://127.0.0.1:16527/v1"));
        assert_eq!(v["model"]["name"].as_str(), Some("openhydra/auto")); // Hermes' model-id field is `name`
        assert_eq!(v["model"]["api_key"].as_str(), Some("oh-local"));
    }

    #[test]
    fn hermes_merge_preserves_other_keys_and_is_idempotent() {
        // A prior model block (different provider) + an unrelated top-level key.
        let existing = "terminal:\n  backend: local\nmodel:\n  provider: openai\n  name: gpt-4\n  reasoning: high\n";
        let (out, action) = merge_hermes_yaml(existing, "http://h/v1", "oh-local").unwrap();
        assert_eq!(action, "added"); // no base_url in the prior model block
        let v: serde_yaml::Value = serde_yaml::from_str(&out).unwrap();
        assert_eq!(v["terminal"]["backend"].as_str(), Some("local")); // top-level untouched
        assert_eq!(v["model"]["reasoning"].as_str(), Some("high")); // unknown model sub-key preserved
        assert_eq!(v["model"]["provider"].as_str(), Some("custom")); // overwritten to custom
        assert_eq!(v["model"]["name"].as_str(), Some("openhydra/auto")); // pointed at OpenHydra
        // Idempotent: base_url now present → second run reports "updated", no dupes.
        let (_out2, action2) = merge_hermes_yaml(&out, "http://h/v1", "oh-local").unwrap();
        assert_eq!(action2, "updated");
    }

    #[test]
    fn pi_merge_adds_provider_and_preserves_others() {
        let existing = r#"{"providers":{"other":{"baseUrl":"http://x/v1","api":"openai-completions","models":[]}}}"#;
        let (out, action) = merge_pi_models_json(existing, "http://127.0.0.1:16527/v1", &[], "oh-local").unwrap();
        assert_eq!(action, "added");
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["providers"]["other"]["baseUrl"], "http://x/v1"); // other provider untouched
        assert_eq!(v["providers"]["openhydra"]["api"], "openai-completions");
        assert_eq!(v["providers"]["openhydra"]["baseUrl"], "http://127.0.0.1:16527/v1");
        // Bare `auto` id — Pi splits `--model provider/model` on `/`.
        assert_eq!(v["providers"]["openhydra"]["models"][0]["id"], "auto");
        assert_eq!(v["providers"]["openhydra"]["models"][0]["cost"]["input"], 0); // rich shape Pi expects
        // Idempotent: replaces our provider, keeps the other.
        let (out2, action2) = merge_pi_models_json(&out, "http://127.0.0.1:16527/v1", &[], "oh-local").unwrap();
        assert_eq!(action2, "updated");
        let v2: Value = serde_json::from_str(&out2).unwrap();
        assert_eq!(v2["providers"].as_object().unwrap().len(), 2); // other + openhydra, no dupe
    }

    /// Atomic config writes (2 Dec 2026): the whole new content, owner-only, and no temporary
    /// file left beside it.
    #[test]
    fn a_config_write_replaces_the_file_whole_and_leaves_nothing_behind() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        std::fs::write(&path, r#"{"theme":"dark"}"#).unwrap();
        write_private(&path, r#"{"env":{"ANTHROPIC_API_KEY":"oh-test"}}"#).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), r#"{"env":{"ANTHROPIC_API_KEY":"oh-test"}}"#);
        let names: Vec<String> = std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(names, vec!["settings.json".to_string()], "no temporary file left");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        }
    }

    /// A write that can't complete leaves the user's file exactly as it was (before, the file was
    /// truncated first, so a failure part-way left it empty or cut short).
    #[cfg(unix)]
    #[test]
    fn a_failed_config_write_leaves_the_old_file_whole() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "model = \"mine\"\n").unwrap();
        // The folder takes no new files: the temporary file can't be made.
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
        let blocked = std::fs::File::create(dir.path().join("probe")).is_err();
        if blocked {
            assert!(write_private(&path, "model = \"ours\"\n").is_err());
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "model = \"mine\"\n");
        }
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        if !blocked {
            eprintln!("skipped: running as a user that ignores folder permissions (root)");
        }
    }

    /// A config kept in a dotfiles folder behind a symlink: the file it points to is replaced, and
    /// the link stays a link.
    #[cfg(unix)]
    #[test]
    fn a_symlinked_config_is_written_through_and_stays_a_link() {
        let dir = tempfile::tempdir().unwrap();
        let dotfiles = dir.path().join("dotfiles");
        let home = dir.path().join("home");
        std::fs::create_dir_all(&dotfiles).unwrap();
        std::fs::create_dir_all(&home).unwrap();
        let real = dotfiles.join("settings.json");
        std::fs::write(&real, r#"{"theme":"dark"}"#).unwrap();
        let link = home.join("settings.json");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        write_private(&link, r#"{"theme":"light"}"#).unwrap();
        assert!(std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink(), "still a link");
        assert_eq!(std::fs::read_to_string(&real).unwrap(), r#"{"theme":"light"}"#);
        assert_eq!(std::fs::read_dir(&dotfiles).unwrap().count(), 1, "no temporary file left");
        assert_eq!(std::fs::read_dir(&home).unwrap().count(), 1);
    }
}
