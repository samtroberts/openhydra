// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! What a local engine says about memory (18 Dec 2026), read for the desktop's Engines screen only.
//!
//! Some engines report how much memory they have or use; the app reads this computer's memory itself
//! (`hostinfo`). Comparing the two tells the person what the app can't know otherwise: that an engine
//! runs on other hardware (an Exo cluster, an engine reached through a tunnel), so "fits this
//! computer" doesn't describe its models, or that an Ollama model runs partly on the processor.
//!
//! - **Exo**: `GET /state` → `nodeMemory` (each node's `ramTotal.inBytes`) and `nodeIdentities`
//!   (`chipId`). The adapter already fetches `/state` for its models: no request more.
//! - **ComfyUI**: `GET /system_stats` → `system.ram_total` and each device's `type` / `vram_total`.
//! - **Ollama**: `GET /api/ps` → each loaded model's `size` and `size_vram`.
//! - llama.cpp (single-model server), LM Studio, vLLM, SGLang: nothing read (see
//!   `docs/plans-2026-12-18/engine-memory.md` for why).
//!
//! **Local only.** These figures are a stranger's input, bounded here and used for nothing but showing:
//! [`EngineMemory`] is deliberately not `Serialize`, the provider never asks for it (only the desktop's
//! own detection does, [`crate::detect::detect_engines_with_memory`]), and nothing of it goes into an
//! announcement, a card, a receipt, a status endpoint or a log. It is not a check of anything.

use serde_json::Value;

/// The largest figure taken as real: 1 PiB. Anything above is "not reported".
pub const MAX_BYTES: u64 = 1 << 50;
/// At most this many nodes, devices or loaded models are read; more is taken as an unreadable answer
/// (nodes, devices) or cut (loaded models).
pub const MAX_ITEMS: usize = 64;
/// A chip or device-type name longer than this is cut.
const MAX_NAME: usize = 64;
/// A model name longer than this is dropped (it can't be one of the engine's own).
const MAX_MODEL_NAME: usize = 256;

/// What one engine reports about memory. Empty parts mean "not reported". Not `Serialize`: it never
/// leaves this computer (the desktop builds its own view for its page).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EngineMemory {
    /// Exo: the devices of the cluster, each with its memory (0: not readable) and chip ("" unknown).
    pub devices: Vec<DeviceMemory>,
    /// ComfyUI: the memory of the system it runs on (inside a container: the container's limit).
    pub ram_bytes: u64,
    /// ComfyUI: its graphics cards (devices other than the processor and Apple's GPU).
    pub cards: Vec<CardMemory>,
    /// ComfyUI: it runs on Apple's GPU (`mps`), which shares the system's memory.
    pub unified: bool,
    /// Ollama: the loaded models only partly on the graphics card, by the name Ollama gives them.
    pub partly_on_processor: Vec<String>,
}

impl EngineMemory {
    pub fn is_empty(&self) -> bool {
        self.devices.is_empty() && self.ram_bytes == 0 && self.cards.is_empty() && !self.unified && self.partly_on_processor.is_empty()
    }
}

/// One Exo node.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeviceMemory {
    pub ram_bytes: u64,
    pub chip: String,
}

/// One ComfyUI graphics device.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CardMemory {
    /// torch's device type (`cuda`, `xpu`, `npu`, …), lower case.
    pub kind: String,
    pub vram_bytes: u64,
}

/// A memory figure: a positive whole number of bytes up to [`MAX_BYTES`]; anything else (missing,
/// text, negative, zero, not finite, too large) is `None`.
fn bytes(v: Option<&Value>) -> Option<u64> {
    let v = v?;
    // A float is cut to a whole number; Rust's cast saturates (a negative one is 0, a huge one
    // u64::MAX), so the one range check below rejects both.
    let n = v.as_u64().or_else(|| v.as_f64().map(|f| f as u64))?;
    (n > 0 && n <= MAX_BYTES).then_some(n)
}

/// A short name from the engine: printable, trimmed, cut to `max` characters; "" for a missing one or
/// Exo's "Unknown…" placeholders.
fn name(v: Option<&Value>, max: usize) -> String {
    let s: String = v.and_then(Value::as_str).unwrap_or("").chars().filter(|c| !c.is_control()).collect();
    let s = s.trim();
    if s.is_empty() || s.to_ascii_lowercase().starts_with("unknown") {
        return String::new();
    }
    s.chars().take(max).collect::<String>().trim().to_string()
}

/// Exo: from `/state`'s `nodeMemory` and `nodeIdentities` (both keyed by node id). `None` when no node
/// is listed, or the answer is unreadable (not an object, more than [`MAX_ITEMS`] nodes).
pub fn exo_memory(node_memory: &Value, node_identities: &Value) -> Option<EngineMemory> {
    let nodes = node_memory.as_object()?;
    if nodes.is_empty() || nodes.len() > MAX_ITEMS {
        return None;
    }
    let mut ids: Vec<&String> = nodes.keys().collect();
    ids.sort();
    let devices = ids
        .into_iter()
        .map(|id| DeviceMemory {
            ram_bytes: bytes(nodes[id].get("ramTotal").and_then(|r| r.get("inBytes"))).unwrap_or(0),
            chip: name(node_identities.get(id).and_then(|n| n.get("chipId")), MAX_NAME),
        })
        .collect();
    Some(EngineMemory { devices, ..Default::default() })
}

/// ComfyUI: from `GET /system_stats`. `None` when the answer is unreadable or says nothing usable.
pub fn comfyui_memory(json: &str) -> Option<EngineMemory> {
    let v: Value = serde_json::from_str(json).ok()?;
    let ram_bytes = bytes(v.get("system").and_then(|s| s.get("ram_total"))).unwrap_or(0);
    let mut cards = Vec::new();
    let mut unified = false;
    if let Some(devs) = v.get("devices").and_then(Value::as_array).filter(|d| d.len() <= MAX_ITEMS) {
        for d in devs {
            let kind = name(d.get("type"), MAX_NAME).to_ascii_lowercase();
            match kind.as_str() {
                "" | "cpu" => {}
                // Apple's GPU shares the system's memory: ComfyUI reports the system's figure for it.
                "mps" => unified = true,
                _ => {
                    if let Some(vram_bytes) = bytes(d.get("vram_total")) {
                        cards.push(CardMemory { kind, vram_bytes });
                    }
                }
            }
        }
    }
    let m = EngineMemory { ram_bytes, cards, unified, ..Default::default() };
    (!m.is_empty()).then_some(m)
}

/// Ollama: from `GET /api/ps`, the loaded models only partly on the graphics card — as Ollama's own
/// `ollama ps` says "x%/y% CPU/GPU": `size_vram` above 0 and below `size`. A model wholly on the
/// processor (`size_vram` 0, as on a computer without a usable graphics card) isn't listed, nor one
/// whose processor share rounds to 0 %. `None` when the answer is unreadable.
pub fn ollama_partly_on_processor(json: &str) -> Option<EngineMemory> {
    let v: Value = serde_json::from_str(json).ok()?;
    let models = v.get("models")?.as_array()?;
    let mut partly = Vec::new();
    for m in models.iter().take(MAX_ITEMS) {
        let id = m.get("model").or_else(|| m.get("name")).and_then(Value::as_str).unwrap_or("").trim();
        if id.is_empty() || id.chars().count() > MAX_MODEL_NAME || id.chars().any(char::is_control) {
            continue;
        }
        let (Some(size), Some(vram)) = (bytes(m.get("size")), bytes(m.get("size_vram"))) else { continue };
        // More on the card than in all: Ollama's own "Unknown". All on the card (equal) is left to the
        // 0 % rule below.
        if vram > size {
            continue;
        }
        let cpu_percent = ((size - vram) as f64 / size as f64 * 100.0).round();
        if cpu_percent >= 1.0 && !partly.iter().any(|p: &String| p == id) {
            partly.push(id.to_string());
        }
    }
    Some(EngineMemory { partly_on_processor: partly, ..Default::default() })
}

/// Is `ps_name` (a name from Ollama's `/api/ps`) the model `tag` (a name from its `/api/tags`)? The
/// same name, or the same with Ollama's implied `:latest`.
pub fn ollama_same_model(ps_name: &str, tag: &str) -> bool {
    let full = |s: &str| if s.rsplit('/').next().is_some_and(|last| last.contains(':')) { s.to_ascii_lowercase() } else { format!("{}:latest", s.to_ascii_lowercase()) };
    full(ps_name) == full(tag)
}

/// A transport for the adapters' tests that answers one GET (the route ending in `route`) and refuses
/// everything else, counting the requests made.
#[cfg(test)]
pub(crate) struct OneAnswer {
    route: &'static str,
    answer: std::cell::RefCell<Option<Result<String, crate::adapter::AdapterError>>>,
    calls: std::cell::Cell<u32>,
}

#[cfg(test)]
impl OneAnswer {
    pub(crate) fn new(route: &'static str, answer: Result<String, crate::adapter::AdapterError>) -> Self {
        Self { route, answer: std::cell::RefCell::new(Some(answer)), calls: Default::default() }
    }
    pub(crate) fn calls(&self) -> u32 {
        self.calls.get()
    }
}

#[cfg(test)]
impl crate::adapter::HttpClient for OneAnswer {
    fn get(&self, url: &str) -> Result<String, crate::adapter::AdapterError> {
        use crate::adapter::AdapterError;
        self.calls.set(self.calls.get() + 1);
        if !url.ends_with(self.route) {
            return Err(AdapterError::Http(format!("unexpected GET {url}")));
        }
        self.answer.borrow_mut().take().unwrap_or_else(|| Err(AdapterError::Http("asked twice".into())))
    }
    fn post_json(&self, url: &str, _body: &str) -> Result<String, crate::adapter::AdapterError> {
        Err(crate::adapter::AdapterError::Http(format!("unexpected POST {url}")))
    }
    fn post_stream(&self, url: &str, _body: &str) -> Result<Box<dyn Iterator<Item = Result<String, crate::adapter::AdapterError>>>, crate::adapter::AdapterError> {
        Err(crate::adapter::AdapterError::Http(format!("unexpected POST {url}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const GIB: u64 = 1 << 30;

    /// The two nodes of Exo's own fixture (`app/EXO/EXOTests/Fixtures/state.json`), as they are there.
    fn exo_fixture() -> (Value, Value) {
        (
            json!({
                "this": { "ramTotal": { "inBytes": 206158430208u64 }, "ramAvailable": { "inBytes": 162135015424u64 },
                          "swapTotal": { "inBytes": 0 }, "swapAvailable": { "inBytes": 0 }, "gpuWorkingSet": null },
                "other": { "ramTotal": { "inBytes": 68719476736u64 }, "ramAvailable": { "inBytes": 55834574848u64 },
                           "swapTotal": { "inBytes": 0 }, "swapAvailable": { "inBytes": 0 }, "gpuWorkingSet": null }
            }),
            json!({
                "this": { "modelId": "Mac Studio", "chipId": "Apple M3 Ultra", "friendlyName": "Studio", "osVersion": "26.0", "osBuildVersion": "25A354" },
                "other": { "modelId": "Mac mini", "chipId": "Apple M4 Pro", "friendlyName": "Unknown", "osVersion": "26.0", "osBuildVersion": "25A354" }
            }),
        )
    }

    #[test]
    fn exo_reads_each_node_of_its_own_fixture() {
        let (mem, ids) = exo_fixture();
        let m = exo_memory(&mem, &ids).unwrap();
        assert_eq!(
            m.devices,
            vec![
                DeviceMemory { ram_bytes: 68719476736, chip: "Apple M4 Pro".into() },
                DeviceMemory { ram_bytes: 206158430208, chip: "Apple M3 Ultra".into() },
            ]
        );
        assert!(m.cards.is_empty() && m.ram_bytes == 0 && m.partly_on_processor.is_empty());
    }

    #[test]
    fn exo_unreadable_parts_are_not_reported() {
        // Missing, text, negative, zero, fractional-but-fine and too large figures; an unknown chip.
        let mem = json!({
            "a": { "ramTotal": { "inBytes": -5 } },
            "b": { "ramTotal": { "inBytes": "lots" } },
            "c": { "ramTotal": { "inBytes": 0 } },
            "d": {},
            "e": { "ramTotal": { "inBytes": 1e30 } },
            "f": { "ramTotal": { "inBytes": 17179869184.0 } },
            "g": { "ramTotal": { "inBytes": u64::MAX } },
        });
        let ids = json!({ "f": { "chipId": "Unknown Chip" }, "g": { "chipId": "Apple\u{0007} M2 " } });
        let m = exo_memory(&mem, &ids).unwrap();
        let got: Vec<(u64, &str)> = m.devices.iter().map(|d| (d.ram_bytes, d.chip.as_str())).collect();
        assert_eq!(got, vec![(0, ""), (0, ""), (0, ""), (0, ""), (0, ""), (16 * GIB, ""), (0, "Apple M2")]);
    }

    #[test]
    fn exo_with_no_nodes_or_a_strange_answer_reports_nothing() {
        assert_eq!(exo_memory(&json!({}), &json!({})), None);
        assert_eq!(exo_memory(&Value::Null, &Value::Null), None);
        assert_eq!(exo_memory(&json!("x"), &json!([])), None);
        let many: serde_json::Map<String, Value> = (0..=MAX_ITEMS).map(|i| (format!("n{i}"), json!({ "ramTotal": { "inBytes": GIB } }))).collect();
        assert_eq!(exo_memory(&Value::Object(many), &Value::Null), None, "more nodes than any real cluster: unreadable");
    }

    #[test]
    fn exo_cuts_a_long_chip_name() {
        let long = "Apple ".to_string() + &"M".repeat(500);
        let m = exo_memory(&json!({ "n": { "ramTotal": { "inBytes": GIB } } }), &json!({ "n": { "chipId": long } })).unwrap();
        assert_eq!(m.devices[0].chip.chars().count(), MAX_NAME);
    }

    /// ComfyUI's `/system_stats` as `server.py` builds it (a CUDA computer; fields trimmed of versions).
    fn comfy(ram: Value, devices: Value) -> String {
        json!({ "system": { "os": "linux", "ram_total": ram, "ram_free": 1000, "comfyui_version": "0.4.0", "python_version": "3.12",
                            "pytorch_version": "2.7", "embedded_python": false, "argv": ["main.py"] },
                "devices": devices }).to_string()
    }

    #[test]
    fn comfyui_reads_the_system_and_its_graphics_cards() {
        let j = comfy(json!(68719476736u64), json!([
            { "name": "cuda:0 NVIDIA GeForce RTX 4090 : cudaMallocAsync", "type": "cuda", "index": 0,
              "vram_total": 25393692672u64, "vram_free": 24000000000u64, "torch_vram_total": 0, "torch_vram_free": 0 },
            { "name": "cuda:1 NVIDIA GeForce RTX 4090", "type": "cuda", "index": 1, "vram_total": 25393692672u64, "vram_free": 1 }
        ]));
        let m = comfyui_memory(&j).unwrap();
        assert_eq!(m.ram_bytes, 64 * GIB);
        assert_eq!(m.cards, vec![CardMemory { kind: "cuda".into(), vram_bytes: 25393692672 }; 2]);
        assert!(!m.unified && m.devices.is_empty());
    }

    #[test]
    fn comfyui_on_a_mac_or_the_processor_has_no_graphics_card() {
        let mac = comfyui_memory(&comfy(json!(17179869184u64), json!([{ "name": "mps", "type": "mps", "index": null, "vram_total": 17179869184u64, "vram_free": 1 }]))).unwrap();
        assert!(mac.unified && mac.cards.is_empty() && mac.ram_bytes == 16 * GIB);
        let cpu = comfyui_memory(&comfy(json!(8589934592u64), json!([{ "name": "cpu", "type": "cpu", "index": null, "vram_total": 8589934592u64, "vram_free": 1 }]))).unwrap();
        assert!(!cpu.unified && cpu.cards.is_empty() && cpu.ram_bytes == 8 * GIB);
    }

    #[test]
    fn comfyui_bad_figures_are_not_reported() {
        let m = comfyui_memory(&comfy(json!(-1), json!([
            { "type": "cuda", "vram_total": 0 }, { "type": "cuda", "vram_total": -3 }, { "type": "cuda", "vram_total": "24GB" },
            { "type": "cuda", "vram_total": 1e300 }, { "type": "cuda" }, { "vram_total": 1000 }, { "type": "xpu", "vram_total": 1000.0 }
        ])))
        .unwrap();
        assert_eq!(m.ram_bytes, 0);
        assert_eq!(m.cards, vec![CardMemory { kind: "xpu".into(), vram_bytes: 1000 }]);
        // Nothing usable at all, or not JSON, or not the shape: not reported.
        assert_eq!(comfyui_memory(&comfy(json!(0), json!([]))), None);
        assert_eq!(comfyui_memory(&comfy(json!(1e300), json!("x"))), None, "too large and no devices");
        assert_eq!(comfyui_memory("<html>"), None);
        assert_eq!(comfyui_memory("[]"), None);
        assert_eq!(comfyui_memory("{}"), None);
        let many: Vec<Value> = (0..=MAX_ITEMS).map(|_| json!({ "type": "cuda", "vram_total": GIB })).collect();
        let m = comfyui_memory(&comfy(json!(GIB), Value::Array(many))).unwrap();
        assert!(m.cards.is_empty(), "more devices than any real computer: devices unreadable");
    }

    /// Ollama's `/api/ps` as `server/routes.go` `PsHandler` builds it.
    fn ps(models: Value) -> String {
        json!({ "models": models }).to_string()
    }
    fn loaded(name: &str, size: Value, vram: Value) -> Value {
        json!({ "name": name, "model": name, "size": size, "digest": "2ae6f6dd", "details": { "format": "gguf", "family": "llama" },
                "expires_at": "2026-12-18T14:38:31.83753-07:00", "size_vram": vram, "context_length": 4096 })
    }

    #[test]
    fn ollama_lists_a_model_only_partly_on_the_graphics_card() {
        let j = ps(json!([
            loaded("mistral:latest", json!(5137025024u64), json!(5137025024u64)), // all on the card
            loaded("qwen3:32b", json!(21474836480u64), json!(10737418240u64)),    // half
            loaded("tinyllama:latest", json!(637700138), json!(0)),               // all on the processor
            loaded("big:1", json!(1000000), json!(999999)),                       // rounds to 0 % processor
            loaded("odd:1", json!(1000), json!(2000)),                            // more on the card than in all: unknown
        ]));
        assert_eq!(ollama_partly_on_processor(&j).unwrap().partly_on_processor, vec!["qwen3:32b".to_string()]);
    }

    #[test]
    fn ollama_bad_answers_list_nothing() {
        assert_eq!(ollama_partly_on_processor(&ps(json!([]))).unwrap().partly_on_processor, Vec::<String>::new());
        let j = ps(json!([
            loaded("neg:1", json!(-10), json!(5)), loaded("str:1", json!("10"), json!(5)), loaded("zero:1", json!(0), json!(0)),
            loaded("huge:1", json!(u64::MAX), json!(5)), loaded("", json!(10), json!(5)), loaded(&"x".repeat(300), json!(10), json!(5)),
            json!({ "name": "nosize:1", "size_vram": 5 }),
        ]));
        assert!(ollama_partly_on_processor(&j).unwrap().partly_on_processor.is_empty());
        assert_eq!(ollama_partly_on_processor("not json"), None);
        assert_eq!(ollama_partly_on_processor("{}"), None);
        assert_eq!(ollama_partly_on_processor(r#"{"models":{}}"#), None);
        // A great many loaded models: only the first MAX_ITEMS are read.
        let many: Vec<Value> = (0..200).map(|i| loaded(&format!("m{i}:1"), json!(100), json!(50))).collect();
        assert_eq!(ollama_partly_on_processor(&ps(Value::Array(many))).unwrap().partly_on_processor.len(), MAX_ITEMS);
    }

    #[test]
    fn ollama_names_match_with_the_implied_latest() {
        assert!(ollama_same_model("llama3.2:1b", "llama3.2:1b"));
        assert!(ollama_same_model("mistral", "mistral:latest"));
        assert!(ollama_same_model("Mistral:latest", "mistral"));
        assert!(ollama_same_model("hf.co/org/Model-GGUF", "hf.co/org/Model-GGUF:latest"));
        assert!(!ollama_same_model("mistral:7b", "mistral:latest"));
        assert!(!ollama_same_model("llama3.2:1b", "llama3.2:3b"));
    }

    /// Nothing of it leaves the computer: outside the adapters that read it and the desktop's own
    /// detection, no code of the agent names it (announcements, cards, receipts, status, serving).
    #[test]
    fn only_the_adapters_and_the_desktops_detection_name_it() {
        let src = env!("CARGO_MANIFEST_DIR");
        let mut found = Vec::new();
        let mut stack = vec![std::path::PathBuf::from(src).join("src")];
        while let Some(dir) = stack.pop() {
            for e in std::fs::read_dir(&dir).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    let text = std::fs::read_to_string(&p).unwrap();
                    if text.contains("memory_report") || text.contains("engine_memory") {
                        found.push(p.strip_prefix(src).unwrap().to_string_lossy().replace('\\', "/"));
                    }
                }
            }
        }
        found.sort();
        assert_eq!(found, ["src/adapter.rs", "src/adapters/comfyui.rs", "src/adapters/exo.rs", "src/adapters/ollama.rs", "src/detect.rs", "src/engine_memory.rs", "src/lib.rs"]);
        // In detection, only the desktop's own function asks; the provider's MultiAdapter doesn't.
        let detect = include_str!("detect.rs");
        assert_eq!(detect.matches(".memory_report()").count(), 1);
        assert!(detect.find(".memory_report()").unwrap() < detect.find("fn probe_one").unwrap());
        assert!(!detect[detect.find("impl EngineAdapter for MultiAdapter").unwrap()..].contains("memory_report"));
    }
}
