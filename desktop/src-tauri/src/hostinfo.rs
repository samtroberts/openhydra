// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Host hardware probe — CPU / RAM / GPU(s), shown in the UI (like LM Studio's system panel)
//! so the user sees what they're running on and which models fit.
//!
//! Per-OS, using only stock system tools (no extra crates): macOS `sysctl` +
//! `system_profiler`; Linux `/proc` + `nvidia-smi`/`lspci`; Windows `wmic` + `nvidia-smi`.
//! The command-runners are thin; the **parsing is pure and unit-tested** against fixtures for
//! all three OSes (only the macOS path can run live in CI here).
//!
//! Apple Silicon has **unified memory** (the GPU shares system RAM), so its GPU entry is
//! flagged `unified: true` with `vram_bytes = ram_bytes` rather than a separate pool.


use serde::Serialize;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct GpuInfo {
    pub name: String,
    /// Dedicated VRAM in bytes; `None` when the tool didn't report it. For unified memory this
    /// equals `ram_bytes`.
    pub vram_bytes: Option<u64>,
    /// True on Apple Silicon (GPU shares system RAM) — the UI labels it "unified".
    pub unified: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct SystemInfo {
    pub os: String,
    pub arch: String,
    /// Human CPU/chip name, e.g. "Apple M1" / "AMD Ryzen 9 7900X" / "13th Gen Intel Core i7".
    pub cpu: String,
    pub ram_bytes: u64,
    pub gpus: Vec<GpuInfo>,
}

/// What a Tier-2 engine (vLLM/ComfyUI/Exo) needs, probed so the installer can pick a path
/// (Docker-first → uv venv) and **block with an actionable message on a system prereq we
/// can't install for the user** (an NVIDIA driver needs sudo/reboot). Serializable so the UI
/// can show the report too.
#[derive(Debug, Clone, Serialize, PartialEq, Eq, Default)]
pub struct Prereqs {
    /// NVIDIA driver version from `nvidia-smi` (e.g. "535.104.05"); `None` = no usable GPU.
    pub nvidia_driver: Option<String>,
    pub docker: bool,
    pub uv: bool,
    /// Python version (e.g. "3.11.6") from `python3`/`python`; `None` if absent.
    pub python: Option<String>,
}

/// Probe the Tier-2 prerequisites (stock tools only; never fails).
pub fn probe_prereqs() -> Prereqs {
    Prereqs {
        nvidia_driver: run("nvidia-smi", &["--query-gpu=driver_version", "--format=csv,noheader"])
            .and_then(|s| parse_first_nonempty(&s)),
        docker: run("docker", &["--version"]).is_some(),
        uv: run("uv", &["--version"]).is_some(),
        python: run("python3", &["--version"])
            .or_else(|| run("python", &["--version"]))
            .and_then(|s| parse_python_version(&s)),
    }
}

fn parse_first_nonempty(s: &str) -> Option<String> {
    s.lines().map(str::trim).find(|l| !l.is_empty()).map(str::to_string)
}

/// "Python 3.11.6" → "3.11.6".
fn parse_python_version(s: &str) -> Option<String> {
    s.split_whitespace()
        .find(|t| t.chars().next().is_some_and(|c| c.is_ascii_digit()))
        .map(str::to_string)
}

/// How long a hardware command may take: past it, the line goes on without that fact.
const COMMAND_LIMIT: std::time::Duration = std::time::Duration::from_secs(10);
/// For `wmic` (a fallback only): a stuck one must not hold the line up (Windows confirm run 11 Dec).
const FALLBACK_LIMIT: std::time::Duration = std::time::Duration::from_secs(3);

fn run(program: &str, args: &[&str]) -> Option<String> {
    run_within(program, args, COMMAND_LIMIT)
}

/// `program`'s output when it succeeds within `limit`; stopped and `None` past it.
fn run_within(program: &str, args: &[&str], limit: std::time::Duration) -> Option<String> {
    use std::io::Read;
    let mut child = crate::proc::command(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    // Read on a thread, so a full pipe can't stall the child while it is waited for.
    let mut out = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = out.read_to_end(&mut buf);
        buf
    });
    let until = std::time::Instant::now() + limit;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) if std::time::Instant::now() < until => std::thread::sleep(std::time::Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let buf = reader.join().unwrap_or_default();
    status.filter(|s| s.success()).map(|_| String::from_utf8_lossy(&buf).into_owned())
}

/// Probe the host. Never fails — unknown fields fall back to `std::env::consts` / "Unknown".
pub fn probe() -> SystemInfo {
    crate::note_slow_probe();
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    match std::env::consts::OS {
        "macos" => probe_macos(os, arch),
        "linux" => probe_linux(os, arch),
        "windows" => probe_windows(os, arch),
        _ => SystemInfo { os, arch, cpu: "Unknown".into(), ram_bytes: 0, gpus: vec![] },
    }
}

// ── macOS ──

fn probe_macos(os: String, arch: String) -> SystemInfo {
    let cpu = run("sysctl", &["-n", "machdep.cpu.brand_string"])
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Apple".into());
    let ram_bytes = run("sysctl", &["-n", "hw.memsize"])
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let gpus = run("system_profiler", &["SPDisplaysDataType"])
        .and_then(|sp| parse_macos_gpu(&sp))
        .map(|(name, cores)| {
            let name = match cores {
                Some(c) => format!("{name} ({c}-core GPU)"),
                None => name,
            };
            // Apple Silicon = unified memory; report the shared pool as VRAM.
            vec![GpuInfo { name, vram_bytes: Some(ram_bytes), unified: true }]
        })
        .unwrap_or_default();
    SystemInfo { os, arch, cpu, ram_bytes, gpus }
}

/// Pull the GPU chipset name + core count out of `system_profiler SPDisplaysDataType`.
fn parse_macos_gpu(sp: &str) -> Option<(String, Option<u32>)> {
    let name = sp
        .lines()
        .find_map(|l| l.trim().strip_prefix("Chipset Model:"))
        .map(|s| s.trim().to_string())?;
    let cores = sp
        .lines()
        .find_map(|l| l.trim().strip_prefix("Total Number of Cores:"))
        .and_then(|s| s.trim().parse::<u32>().ok());
    Some((name, cores))
}

// ── Linux ──

fn probe_linux(os: String, arch: String) -> SystemInfo {
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|c| parse_cpuinfo_model(&c))
        .unwrap_or_else(|| "Unknown CPU".into());
    let ram_bytes = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| parse_meminfo_kb(&m))
        .unwrap_or(0);
    let gpus = probe_gpus_nvidia_smi().unwrap_or_else(|| {
        // No NVIDIA tool → best-effort name from lspci, no VRAM figure.
        run("sh", &["-c", "lspci | grep -Ei 'vga|3d|display'"])
            .map(|s| parse_lspci_gpus(&s))
            .unwrap_or_default()
    });
    SystemInfo { os, arch, cpu, ram_bytes, gpus }
}

fn parse_cpuinfo_model(cpuinfo: &str) -> Option<String> {
    cpuinfo
        .lines()
        .find(|l| l.starts_with("model name"))
        .and_then(|l| l.split(':').nth(1))
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn parse_meminfo_kb(meminfo: &str) -> Option<u64> {
    meminfo
        .lines()
        .find(|l| l.starts_with("MemTotal:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|kb| kb.parse::<u64>().ok())
        .map(|kb| kb * 1024)
}

fn parse_lspci_gpus(lspci: &str) -> Vec<GpuInfo> {
    lspci
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            // "01:00.0 VGA compatible controller: NVIDIA Corporation AD102 [GeForce RTX 4090]"
            let name = l.splitn(3, ':').nth(2).unwrap_or(l).trim().to_string();
            GpuInfo { name, vram_bytes: None, unified: false }
        })
        .collect()
}

// ── Windows ──

fn probe_windows(os: String, arch: String) -> SystemInfo {
    let run = |p: &str, a: &[&str]| run_within(p, a, if p == "wmic" { FALLBACK_LIMIT } else { COMMAND_LIMIT });
    probe_windows_with(os, arch, &run, &probe_gpus_nvidia_smi, &openhydra_agent::power::total_memory_bytes)
}

/// [`probe_windows`] with the command runner and the NVIDIA probe given (tests play a Windows here).
fn probe_windows_with(
    os: String,
    arch: String,
    run: &dyn Fn(&str, &[&str]) -> Option<String>,
    nvidia: &dyn Fn() -> Option<Vec<GpuInfo>>,
    total_memory: &dyn Fn() -> Option<u64>,
) -> SystemInfo {
    // Fast sources first, the same on every Windows: the processor's name and the graphics cards from
    // the registry (`reg`, in every Windows, milliseconds), memory from the system's own call.
    // `wmic` (gone from new Windows 11 installs, Windows run 10 Dec D8) only when those don't answer,
    // time-limited; PowerShell (seconds to start: the hypothesis for the ~12 s before the settings
    // showed, Windows confirm run 11 Dec) only last.
    let wmic = |args: &[&str]| run("wmic", args);
    let cpu = run("reg", &["query", r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0", "/v", "ProcessorNameString"])
        .and_then(|s| parse_reg_sz(&s, "ProcessorNameString"))
        .or_else(|| wmic(&["cpu", "get", "name"]).and_then(|s| parse_wmic_value(&s)))
        .unwrap_or_else(|| "Unknown CPU".into());
    let ram_bytes = total_memory()
        .or_else(|| wmic(&["computersystem", "get", "TotalPhysicalMemory"]).and_then(|s| parse_wmic_value(&s)).and_then(|v| v.parse::<u64>().ok()))
        .or_else(|| {
            run("powershell", &["-NoProfile", "-NonInteractive", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"])
                .and_then(|s| s.trim().parse::<u64>().ok())
        })
        .unwrap_or(0);
    let gpus = nvidia().unwrap_or_else(|| {
        reg_gpus(run)
            .or_else(|| wmic(&["path", "win32_VideoController", "get", "name,AdapterRAM"]).map(|s| parse_wmic_gpus(&s)).filter(|g| !g.is_empty()))
            .or_else(|| {
                run("powershell", &["-NoProfile", "-NonInteractive", "-Command", "Get-CimInstance Win32_VideoController | ForEach-Object { \"$($_.AdapterRAM)`t$($_.Name)\" }"])
                    .map(|s| parse_cim_gpus(&s))
            })
            .unwrap_or_default()
    });
    SystemInfo { os, arch, cpu, ram_bytes, gpus }
}

/// The display adapters' class key in the registry: each adapter is a numbered subkey.
const DISPLAY_CLASS: &str = r"HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";

/// The graphics cards as the registry lists them (`DriverDesc`, and `HardwareInformation.qwMemorySize`
/// for the memory when the driver states it). `None` when nothing is listed.
fn reg_gpus(run: &dyn Fn(&str, &[&str]) -> Option<String>) -> Option<Vec<GpuInfo>> {
    let names = parse_reg_values(&run("reg", &["query", DISPLAY_CLASS, "/s", "/v", "DriverDesc"])?, "DriverDesc");
    let sizes = run("reg", &["query", DISPLAY_CLASS, "/s", "/v", "HardwareInformation.qwMemorySize"])
        .map(|s| parse_reg_values(&s, "HardwareInformation.qwMemorySize"))
        .unwrap_or_default();
    let gpus: Vec<GpuInfo> = names
        .into_iter()
        .map(|(key, name)| {
            let vram_bytes = sizes
                .iter()
                .find(|(k, _)| *k == key)
                .and_then(|(_, v)| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
                .filter(|&b| b > 0);
            GpuInfo { name, vram_bytes, unified: false }
        })
        .collect();
    (!gpus.is_empty()).then_some(gpus)
}

/// Every `(key, value)` of the value `name` in `reg query … /s /v name` output: a key line
/// (`HKEY_…`), then `    name    REG_…    value` lines under it.
fn parse_reg_values(out: &str, name: &str) -> Vec<(String, String)> {
    let mut key = String::new();
    let mut found = Vec::new();
    for l in out.lines().map(|l| l.trim_end_matches('\r')) {
        if l.starts_with("HKEY_") {
            key = l.trim().to_string();
            continue;
        }
        let Some(rest) = l.trim().strip_prefix(name) else { continue };
        let Some(rest) = rest.strip_prefix(char::is_whitespace) else { continue };
        let mut parts = rest.trim_start().splitn(2, char::is_whitespace);
        let (kind, value) = (parts.next().unwrap_or(""), parts.next().unwrap_or("").trim());
        if kind.starts_with("REG_") && !value.is_empty() && !key.is_empty() {
            found.push((key.clone(), value.to_string()));
        }
    }
    found
}

/// A `REG_SZ` value `name` from `reg query … /v name` output (`    name    REG_SZ    value`).
fn parse_reg_sz(out: &str, name: &str) -> Option<String> {
    out.lines().find_map(|l| {
        let rest = l.trim().strip_prefix(name)?.trim_start();
        let v = rest.strip_prefix("REG_SZ")?.trim();
        (!v.is_empty()).then(|| v.to_string())
    })
}

/// `AdapterRAM<TAB>Name` lines (the PowerShell CIM query above); an empty or zero size is unknown.
fn parse_cim_gpus(out: &str) -> Vec<GpuInfo> {
    out.lines()
        .filter_map(|l| {
            let (ram, name) = l.trim_end_matches('\r').split_once('\t')?;
            let name = name.trim();
            (!name.is_empty()).then(|| GpuInfo { name: name.to_string(), vram_bytes: ram.trim().parse::<u64>().ok().filter(|&b| b > 0), unified: false })
        })
        .collect()
}

/// `wmic KEY get FIELD` prints a header line then the value; take the first non-header line.
fn parse_wmic_value(out: &str) -> Option<String> {
    out.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .nth(1) // 0 = the column header
        .map(|s| s.to_string())
}

fn parse_wmic_gpus(out: &str) -> Vec<GpuInfo> {
    // Columns: "AdapterRAM  Name" (wmic orders alphabetically). Header first, then rows.
    let mut lines = out.lines().map(str::trim).filter(|l| !l.is_empty());
    let Some(header) = lines.next() else { return vec![] };
    let name_first = header.to_ascii_lowercase().find("name").unwrap_or(usize::MAX)
        < header.to_ascii_lowercase().find("adapterram").unwrap_or(0);
    lines
        .filter_map(|row| {
            // Split on runs of ≥2 spaces (wmic pads columns).
            let cols: Vec<&str> = row.split("  ").map(str::trim).filter(|s| !s.is_empty()).collect();
            if cols.is_empty() {
                return None;
            }
            let (name, ram) = if name_first {
                (cols.first().copied()?, cols.get(1).copied())
            } else {
                (cols.get(1).copied()?, cols.first().copied())
            };
            let vram_bytes = ram.and_then(|r| r.parse::<u64>().ok()).filter(|&b| b > 0);
            Some(GpuInfo { name: name.to_string(), vram_bytes, unified: false })
        })
        .collect()
}

// ── nvidia-smi (Linux + Windows) ──

fn probe_gpus_nvidia_smi() -> Option<Vec<GpuInfo>> {
    let out = run(
        "nvidia-smi",
        &["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
    )?;
    let gpus = parse_nvidia_csv(&out);
    (!gpus.is_empty()).then_some(gpus)
}

/// Parse `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits` — rows of
/// `NAME, MiB`.
fn parse_nvidia_csv(out: &str) -> Vec<GpuInfo> {
    out.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| {
            let mut parts = l.splitn(2, ',');
            let name = parts.next()?.trim().to_string();
            let mib = parts
                .next()
                .and_then(|s| s.trim().split_whitespace().next())
                .and_then(|s| s.parse::<u64>().ok());
            Some(GpuInfo { name, vram_bytes: mib.map(|m| m * 1024 * 1024), unified: false })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Windows confirm run 11 Dec: the hardware line comes from the registry and the system's own
    /// memory call, with no PowerShell (seconds to start, hypothesis for the ~12 s before settings
    /// showed) and `wmic` only when those don't answer; with both answering, theirs win.
    #[test]
    fn the_registry_and_the_memory_call_win_and_nothing_slow_runs() {
        let calls = std::cell::RefCell::new(Vec::<String>::new());
        let run = |p: &str, a: &[&str]| -> Option<String> {
            calls.borrow_mut().push(p.to_string());
            match p {
                "wmic" => Some("Name\r\nWMIC CPU\r\n".into()),
                "reg" if a.iter().any(|x| x.ends_with("CentralProcessor\\0")) => Some("    ProcessorNameString    REG_SZ    AMD EPYC 7R13 Processor\r\n".into()),
                "reg" if a.contains(&"DriverDesc") => Some(format!("\r\n{GPU_KEY}\\0000\r\n    DriverDesc    REG_SZ    NVIDIA T4\r\n\r\n{GPU_KEY}\\0001\r\n    DriverDesc    REG_SZ    Microsoft Basic Display Adapter\r\n\r\nEnd of search: 2 match(es) found.\r\n")),
                "reg" if a.contains(&"HardwareInformation.qwMemorySize") => Some(format!("\r\n{GPU_KEY}\\0000\r\n    HardwareInformation.qwMemorySize    REG_QWORD    0x3c0000000\r\n\r\nEnd of search: 1 match(es) found.\r\n")),
                _ => None,
            }
        };
        let s = super::probe_windows_with("windows".into(), "x86_64".into(), &run, &|| None, &|| Some(17_179_869_184));
        assert_eq!(s.cpu, "AMD EPYC 7R13 Processor", "the registry wins over wmic");
        assert_eq!(s.ram_bytes, 17_179_869_184, "the memory call wins over wmic");
        assert_eq!(s.gpus.iter().map(|g| (g.name.as_str(), g.vram_bytes)).collect::<Vec<_>>(), [("NVIDIA T4", Some(16_106_127_360)), ("Microsoft Basic Display Adapter", None)]);
        let calls = calls.borrow();
        assert!(!calls.iter().any(|c| c == "powershell" || c == "wmic"), "nothing slow, no wmic: {calls:?}");
    }

    const GPU_KEY: &str = r"HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";

    /// A command that hangs (a stuck `wmic`) is given up after its time limit.
    #[cfg(unix)]
    #[test]
    fn a_hanging_command_is_given_up() {
        let t = std::time::Instant::now();
        assert_eq!(super::run_within("sleep", &["10"], std::time::Duration::from_millis(300)), None);
        assert!(t.elapsed() < std::time::Duration::from_secs(3), "{:?}", t.elapsed());
        assert_eq!(super::run_within("echo", &["hi"], std::time::Duration::from_secs(3)).as_deref(), Some("hi\n"));
    }

    /// Windows run 10 Dec (D8): Windows 11 without `wmic` (removed from new installs) still says
    /// which processor, how much memory and which graphics cards.
    #[test]
    fn windows_without_wmic_still_names_the_processor() {
        let run = |p: &str, a: &[&str]| -> Option<String> {
            match (p, a.first().copied()) {
                ("wmic", _) => None,
                ("reg", Some("query")) => Some("\r\nHKEY_LOCAL_MACHINE\\HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0\r\n    ProcessorNameString    REG_SZ    Intel(R) Core(TM) i7-1165G7 @ 2.80GHz\r\n\r\n".into()),
                ("powershell", _) if a.iter().any(|x| x.contains("Win32_ComputerSystem")) => Some("17010286592\r\n".into()),
                ("powershell", _) if a.iter().any(|x| x.contains("Win32_VideoController")) => Some("1073741824\tIntel(R) Iris(R) Xe Graphics\r\n\tMicrosoft Basic Display Adapter\r\n".into()),
                _ => None,
            }
        };
        let s = super::probe_windows_with("windows".into(), "x86_64".into(), &run, &|| None, &|| None);
        assert_eq!(s.cpu, "Intel(R) Core(TM) i7-1165G7 @ 2.80GHz");
        assert_eq!(s.ram_bytes, 17_010_286_592);
        assert_eq!(s.gpus.iter().map(|g| (g.name.as_str(), g.vram_bytes)).collect::<Vec<_>>(), [("Intel(R) Iris(R) Xe Graphics", Some(1_073_741_824)), ("Microsoft Basic Display Adapter", None)]);
    }

    #[test]
    fn parses_macos_gpu_name_and_cores() {
        let sp = "Graphics/Displays:\n\n    Apple M1:\n\n      Chipset Model: Apple M1\n      Type: GPU\n      Total Number of Cores: 7\n      Vendor: Apple (0x106b)\n";
        assert_eq!(parse_macos_gpu(sp), Some(("Apple M1".to_string(), Some(7))));
        // No core count → still returns the name.
        let sp2 = "      Chipset Model: Apple M3 Max\n      Type: GPU\n";
        assert_eq!(parse_macos_gpu(sp2), Some(("Apple M3 Max".to_string(), None)));
        assert_eq!(parse_macos_gpu("no gpu here"), None);
    }

    #[test]
    fn parses_linux_cpu_and_ram() {
        let cpuinfo = "processor\t: 0\nmodel name\t: AMD Ryzen 9 7900X 12-Core Processor\nflags\t: fpu\n";
        assert_eq!(parse_cpuinfo_model(cpuinfo).as_deref(), Some("AMD Ryzen 9 7900X 12-Core Processor"));
        let meminfo = "MemTotal:       32791528 kB\nMemFree:         1000000 kB\n";
        assert_eq!(parse_meminfo_kb(meminfo), Some(32791528 * 1024));
        assert_eq!(parse_meminfo_kb("nope"), None);
    }

    #[test]
    fn parses_nvidia_smi_csv_to_bytes() {
        let out = "NVIDIA GeForce RTX 4090, 24564\nTesla T4, 15360\n";
        let gpus = parse_nvidia_csv(out);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(gpus[0].vram_bytes, Some(24564 * 1024 * 1024));
        assert!(!gpus[0].unified);
        assert_eq!(gpus[1].name, "Tesla T4");
        assert_eq!(gpus[1].vram_bytes, Some(15360 * 1024 * 1024));
    }

    #[test]
    fn parses_lspci_gpu_names() {
        let lspci = "01:00.0 VGA compatible controller: NVIDIA Corporation AD102 [GeForce RTX 4090]\n";
        let gpus = parse_lspci_gpus(lspci);
        assert_eq!(gpus.len(), 1);
        assert!(gpus[0].name.contains("GeForce RTX 4090"));
        assert_eq!(gpus[0].vram_bytes, None);
    }

    #[test]
    fn parses_tier2_prereq_helpers() {
        assert_eq!(parse_first_nonempty("\n535.104.05\n").as_deref(), Some("535.104.05"));
        assert_eq!(parse_first_nonempty("  \n \n"), None);
        assert_eq!(parse_python_version("Python 3.11.6\n").as_deref(), Some("3.11.6"));
        assert_eq!(parse_python_version("Python 3.12.1").as_deref(), Some("3.12.1"));
        assert_eq!(parse_python_version("no version here"), None);
    }

    #[test]
    fn parses_wmic_value_and_gpus() {
        assert_eq!(parse_wmic_value("Name\nAMD Ryzen 9 7900X\n").as_deref(), Some("AMD Ryzen 9 7900X"));
        assert_eq!(parse_wmic_value("TotalPhysicalMemory\n34078572544\n").as_deref(), Some("34078572544"));
        // wmic orders columns alphabetically: AdapterRAM before Name.
        let gpu_out = "AdapterRAM     Name\n25757220864    NVIDIA GeForce RTX 4090\n";
        let gpus = parse_wmic_gpus(gpu_out);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(gpus[0].vram_bytes, Some(25757220864));
    }
}
