//! "Open OpenHydra when I sign in": one entry in the system's own list of things started at sign-in,
//! read back from the system every time (never a saved flag).
//!
//! * macOS: a LaunchAgent `~/Library/LaunchAgents/<name>.plist`.
//! * Windows: the per-user Run key, `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`, value `<name>`.
//! * Linux: an XDG autostart file, `$XDG_CONFIG_HOME/autostart/<name>.desktop`.
//!
//! `<name>` is the app's identifier (`co.openhydra.desktop`; a renamed build has its own), with
//! `.dev` added for a development build, so a dev build never replaces the installed app's entry.
//! The entry starts this copy's executable with [`HIDDEN_ARG`]: the app then opens in the menu bar /
//! tray without its window. Declared here directly, without a new crate (Windows: a few advapi32
//! calls, as `winjob.rs` does for kernel32).

use serde::Serialize;
use std::path::{Path, PathBuf};

/// The argument a sign-in start passes: open without showing the window.
pub const HIDDEN_ARG: &str = "--hidden";

/// What the Settings switch shows.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct LoginItem {
    /// This system (and this copy of the app) can be registered.
    pub supported: bool,
    /// The entry exists, starts THIS copy, and isn't switched off in the system.
    pub enabled: bool,
    /// The entry exists but starts another copy, at this path.
    pub elsewhere: Option<String>,
    /// The entry is there but switched off in the system's own settings.
    pub disabled_by_system: bool,
    /// Plain words when `supported` is false or something needs saying.
    pub note: Option<String>,
}

/// The entry's name: the identifier, plus `.dev` for a development build.
pub fn entry_name(identifier: &str, dev: bool) -> String {
    if dev { format!("{identifier}.dev") } else { identifier.to_string() }
}

/// Are two program paths the same file? Compared as resolved paths where they exist.
fn same_program(a: &str, b: &Path) -> bool {
    let canon = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    canon(Path::new(a)) == canon(b)
}

/// The state, from what the entry starts (`None`: no entry) and whether the system switched it off.
pub fn state_of(program: Option<String>, disabled: bool, exe: &Path) -> LoginItem {
    match program {
        None => LoginItem { supported: true, ..Default::default() },
        Some(p) if same_program(&p, exe) => LoginItem { supported: true, enabled: !disabled, disabled_by_system: disabled, ..Default::default() },
        Some(p) => LoginItem { supported: true, elsewhere: Some(p), ..Default::default() },
    }
}

// ── macOS: a LaunchAgent ──

#[cfg(any(target_os = "macos", all(test, not(windows))))]
fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&apos;")
}
#[cfg(any(target_os = "macos", test))]
fn xml_unescape(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&")
}

/// The LaunchAgent for `label`, starting `exe` hidden at sign-in, in the graphical session only.
/// Not kept alive: quitting the app stays quit.
#[cfg(any(target_os = "macos", all(test, not(windows))))]
pub fn launch_agent_plist(label: &str, exe: &Path, bundle_id: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>{label}</string>
	<key>ProgramArguments</key>
	<array>
		<string>{exe}</string>
		<string>{HIDDEN_ARG}</string>
	</array>
	<key>RunAtLoad</key>
	<true/>
	<key>LimitLoadToSessionType</key>
	<string>Aqua</string>
	<key>ProcessType</key>
	<string>Interactive</string>
	<key>AssociatedBundleIdentifiers</key>
	<array>
		<string>{bundle}</string>
	</array>
</dict>
</plist>
"#,
        label = xml_escape(label),
        exe = xml_escape(&exe.to_string_lossy()),
        bundle = xml_escape(bundle_id),
    )
}

/// The program a LaunchAgent starts: the first string of `ProgramArguments`, else `Program`.
#[cfg(any(target_os = "macos", test))]
pub fn plist_program(text: &str) -> Option<String> {
    let string_after = |key: &str| -> Option<String> {
        let at = text.find(&format!("<key>{key}</key>"))?;
        let rest = &text[at..];
        let s = rest.find("<string>")? + "<string>".len();
        let e = rest[s..].find("</string>")? + s;
        Some(xml_unescape(rest[s..e].trim()))
    };
    string_after("ProgramArguments").or_else(|| string_after("Program")).filter(|p| !p.is_empty())
}

/// Is `label` switched off in `launchctl print-disabled gui/<uid>` output (`"label" => disabled`, or
/// `=> true` on older macOS)?
#[cfg(any(target_os = "macos", test))]
pub fn launchctl_says_disabled(out: &str, label: &str) -> bool {
    let quoted = format!("\"{label}\"");
    out.lines().any(|l| {
        let l = l.trim();
        l.starts_with(&quoted) && {
            let v = l[quoted.len()..].trim_start().trim_start_matches("=>").trim();
            v == "disabled" || v == "true"
        }
    })
}

// ── Linux: an XDG autostart file ──

/// One argument of a desktop entry's `Exec`, quoted as the Desktop Entry spec asks: in double
/// quotes, with `"`, `` ` ``, `$` and `\` escaped by a backslash, then the string-level escape that
/// doubles every backslash again; `%` is doubled (a field code otherwise).
#[cfg(any(target_os = "linux", all(test, not(windows))))]
fn exec_arg(s: &str) -> String {
    let mut q = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '`' | '$' => {
                q.push_str("\\\\");
                q.push(c);
            }
            '\\' => q.push_str("\\\\\\\\"),
            '%' => q.push_str("%%"),
            _ => q.push(c),
        }
    }
    q.push('"');
    q
}

/// The autostart entry starting `exe` hidden.
#[cfg(any(target_os = "linux", all(test, not(windows))))]
pub fn autostart_entry(app_name: &str, exe: &Path) -> String {
    let name: String = app_name.chars().filter(|c| !c.is_control()).collect();
    format!(
        "[Desktop Entry]\nType=Application\nName={name}\nComment=Starts {name} in the system tray\nExec={} {HIDDEN_ARG}\nTerminal=false\nX-GNOME-Autostart-enabled=true\n",
        exec_arg(&exe.to_string_lossy())
    )
}

#[cfg(any(target_os = "linux", all(test, not(windows))))]
fn entry_value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let mut in_main = false;
    for line in text.lines() {
        let l = line.trim();
        if l.starts_with('[') {
            in_main = l == "[Desktop Entry]";
            continue;
        }
        if in_main {
            if let Some((k, v)) = l.split_once('=') {
                if k.trim() == key {
                    return Some(v.trim());
                }
            }
        }
    }
    None
}

/// The program an autostart entry starts: `Exec`'s first argument, unquoted.
#[cfg(any(target_os = "linux", all(test, not(windows))))]
pub fn autostart_program(text: &str) -> Option<String> {
    let exec = entry_value(text, "Exec")?;
    // The string-level escape first (`\\` → `\`), then the quoting rule.
    let exec = exec.replace("\\\\", "\\");
    let mut out = String::new();
    let mut chars = exec.chars().peekable();
    if chars.peek() == Some(&'"') {
        chars.next();
        while let Some(c) = chars.next() {
            match c {
                '\\' => out.extend(chars.next()),
                '"' => break,
                _ => out.push(c),
            }
        }
    } else {
        out = exec.split_whitespace().next().unwrap_or("").to_string();
    }
    let out = out.replace("%%", "%");
    (!out.is_empty()).then_some(out)
}

/// Is an autostart entry switched off (`Hidden=true`, or GNOME's `X-GNOME-Autostart-enabled=false`)?
#[cfg(any(target_os = "linux", all(test, not(windows))))]
pub fn autostart_disabled(text: &str) -> bool {
    entry_value(text, "Hidden").is_some_and(|v| v.eq_ignore_ascii_case("true"))
        || entry_value(text, "X-GNOME-Autostart-enabled").is_some_and(|v| v.eq_ignore_ascii_case("false"))
}

// ── Windows: the Run key ──

/// The Run value: the quoted program, then [`HIDDEN_ARG`].
#[cfg(any(windows, test))]
pub fn run_value(exe: &Path) -> String {
    format!("\"{}\" {HIDDEN_ARG}", exe.to_string_lossy())
}

/// The program a Run value starts.
#[cfg(any(windows, test))]
pub fn run_value_program(v: &str) -> Option<String> {
    let v = v.trim();
    let p = match v.strip_prefix('"') {
        Some(rest) => rest.split('"').next().unwrap_or(""),
        None => v.split(' ').next().unwrap_or(""),
    };
    (!p.is_empty()).then(|| p.to_string())
}

/// Did Task Manager's Startup tab switch the entry off? `StartupApproved\Run` holds 12 bytes per
/// value; an odd first byte (3) means off, an even one (2, 6) on.
#[cfg(any(windows, test))]
pub fn startup_approved_disabled(bytes: &[u8]) -> bool {
    bytes.first().is_some_and(|b| b & 1 == 1)
}

// ── reading and writing a file entry (macOS, Linux) ──

/// The state of a file entry at `path`, with `program` / `disabled` reading its text.
#[cfg(any(target_os = "macos", target_os = "linux", test))]
pub fn file_state(path: &Path, exe: &Path, program: fn(&str) -> Option<String>, disabled: impl Fn(&str) -> bool) -> LoginItem {
    match std::fs::read_to_string(path) {
        Ok(text) => match program(&text) {
            Some(p) => state_of(Some(p), disabled(&text), exe),
            None => unreadable(),
        },
        Err(_) => state_of(None, false, exe),
    }
}

/// Write `content` to `path` (its folder made if needed), through a temp file and a rename.
#[cfg(any(target_os = "macos", target_os = "linux", all(test, not(windows))))]
pub fn write_entry(path: &Path, content: &str) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, content).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

/// Remove the entry at `path`; already gone is fine.
#[cfg(any(target_os = "macos", target_os = "linux", all(test, not(windows))))]
pub fn remove_entry(path: &Path) -> Result<(), String> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.to_string()),
    }
}

// ── this computer ──

/// The program a sign-in entry should start: this copy's executable (for an AppImage, the
/// `.AppImage` file, not its temporary mount).
pub fn this_program() -> Option<PathBuf> {
    #[cfg(target_os = "linux")]
    if let Some(p) = std::env::var_os("APPIMAGE").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(p));
    }
    std::env::current_exe().ok()
}

/// An entry under this app's name that doesn't say what it starts.
fn unreadable() -> LoginItem {
    LoginItem { supported: true, note: Some("There is a sign-in entry for this app that it can't read. Turning the switch on replaces it.".into()), ..Default::default() }
}

fn unsupported(note: &str) -> LoginItem {
    LoginItem { supported: false, note: Some(note.into()), ..Default::default() }
}

#[cfg(target_os = "macos")]
fn launch_agents_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").filter(|h| !h.is_empty()).map(|h| PathBuf::from(h).join("Library").join("LaunchAgents"))
}

#[cfg(target_os = "macos")]
fn launchctl_domain() -> String {
    // SAFETY: getuid has no preconditions and cannot fail.
    format!("gui/{}", unsafe { libc::getuid() })
}

#[cfg(target_os = "macos")]
fn translocated(exe: &Path) -> bool {
    exe.to_string_lossy().contains("/AppTranslocation/")
}

/// The state read back from the system.
pub fn status(name: &str, _app_name: &str) -> LoginItem {
    let Some(exe) = this_program() else { return unsupported("This app couldn't find its own program file.") };
    #[cfg(target_os = "macos")]
    {
        if translocated(&exe) {
            return unsupported("Move OpenHydra to your Applications folder first: macOS is running it from a temporary place.");
        }
        let Some(dir) = launch_agents_dir() else { return unsupported("Your home folder couldn't be found.") };
        let disabled_list = crate::proc::command("launchctl").args(["print-disabled", &launchctl_domain()]).output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
        file_state(&dir.join(format!("{name}.plist")), &exe, plist_program, |_| launchctl_says_disabled(&disabled_list, name))
    }
    #[cfg(target_os = "linux")]
    {
        let Some(dir) = autostart_dir() else { return unsupported("Your home folder couldn't be found.") };
        file_state(&dir.join(format!("{name}.desktop")), &exe, autostart_program, autostart_disabled)
    }
    #[cfg(windows)]
    {
        match reg::read_string(RUN_KEY, name) {
            Ok(v) => {
                let off = reg::read_binary(APPROVED_KEY, name).ok().flatten().is_some_and(|b| startup_approved_disabled(&b));
                match v.map(|v| run_value_program(&v)) {
                    Some(None) => unreadable(),
                    p => state_of(p.flatten(), off, &exe),
                }
            }
            Err(e) => unsupported(&format!("Windows didn't let this app read its sign-in list: {e}")),
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    {
        let _ = (exe, name);
        unsupported("Starting at sign-in isn't available on this system.")
    }
}

/// Add (`enabled`) or remove this app's entry, then read the state back.
pub fn set(name: &str, app_name: &str, enabled: bool) -> Result<LoginItem, String> {
    let before = status(name, app_name);
    if !before.supported {
        return Err(before.note.unwrap_or_else(|| "Starting at sign-in isn't available here.".into()));
    }
    let exe = this_program().ok_or("this app couldn't find its own program file")?;
    #[cfg(target_os = "macos")]
    {
        let path = launch_agents_dir().ok_or("your home folder couldn't be found")?.join(format!("{name}.plist"));
        if enabled {
            let id = name.strip_suffix(".dev").unwrap_or(name);
            write_entry(&path, &launch_agent_plist(name, &exe, id))?;
            // Switched off in the system before: the user is turning it back on here.
            if before.disabled_by_system {
                let _ = crate::proc::command("launchctl").args(["enable", &format!("{}/{name}", launchctl_domain())]).status();
            }
        } else {
            remove_entry(&path)?;
        }
    }
    #[cfg(target_os = "linux")]
    {
        let path = autostart_dir().ok_or("your home folder couldn't be found")?.join(format!("{name}.desktop"));
        if enabled { write_entry(&path, &autostart_entry(app_name, &exe))? } else { remove_entry(&path)? }
    }
    #[cfg(windows)]
    {
        if enabled {
            reg::set_string(RUN_KEY, name, &run_value(&exe))?;
            // Switched off in Task Manager before: the user is turning it back on here.
            reg::delete_value(APPROVED_KEY, name)?;
        } else {
            reg::delete_value(RUN_KEY, name)?;
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
    let _ = (exe, enabled, app_name);
    Ok(status(name, app_name))
}

#[cfg(target_os = "linux")]
fn autostart_dir() -> Option<PathBuf> {
    let config = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|p| !p.is_empty() && Path::new(p).is_absolute())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").filter(|h| !h.is_empty()).map(|h| PathBuf::from(h).join(".config")))?;
    Some(config.join("autostart"))
}

#[cfg(windows)]
const RUN_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
#[cfg(windows)]
const APPROVED_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run";

/// The few registry calls the Run key needs (advapi32), in the current user's hive only.
#[cfg(windows)]
mod reg {
    use std::ffi::c_void;
    type Hkey = *mut c_void;
    const HKEY_CURRENT_USER: Hkey = 0x8000_0001u32 as i32 as isize as Hkey;
    const KEY_QUERY_VALUE: u32 = 0x0001;
    const KEY_SET_VALUE: u32 = 0x0002;
    const REG_SZ: u32 = 1;
    const REG_BINARY: u32 = 3;
    const ERROR_SUCCESS: i32 = 0;
    const ERROR_FILE_NOT_FOUND: i32 = 2;

    #[link(name = "advapi32")]
    extern "system" {
        fn RegCreateKeyExW(key: Hkey, sub: *const u16, reserved: u32, class: *const u16, options: u32, sam: u32, security: *const c_void, result: *mut Hkey, disposition: *mut u32) -> i32;
        fn RegOpenKeyExW(key: Hkey, sub: *const u16, options: u32, sam: u32, result: *mut Hkey) -> i32;
        fn RegQueryValueExW(key: Hkey, name: *const u16, reserved: *const u32, kind: *mut u32, data: *mut u8, len: *mut u32) -> i32;
        fn RegSetValueExW(key: Hkey, name: *const u16, reserved: u32, kind: u32, data: *const u8, len: u32) -> i32;
        fn RegDeleteValueW(key: Hkey, name: *const u16) -> i32;
        fn RegCloseKey(key: Hkey) -> i32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }
    fn fail(what: &str, code: i32) -> String {
        format!("{what} (Windows error {code})")
    }

    /// An open key, closed when dropped.
    struct Key(Hkey);
    impl Drop for Key {
        fn drop(&mut self) {
            // SAFETY: the handle came from a successful open/create and is closed once.
            unsafe { RegCloseKey(self.0) };
        }
    }

    /// Open `sub` for reading; `None` when it doesn't exist.
    fn open(sub: &str) -> Result<Option<Key>, String> {
        let mut h: Hkey = std::ptr::null_mut();
        // SAFETY: valid NUL-terminated wide string and out-pointer.
        let r = unsafe { RegOpenKeyExW(HKEY_CURRENT_USER, wide(sub).as_ptr(), 0, KEY_QUERY_VALUE | KEY_SET_VALUE, &mut h) };
        match r {
            ERROR_SUCCESS => Ok(Some(Key(h))),
            ERROR_FILE_NOT_FOUND => Ok(None),
            c => Err(fail("couldn't open the key", c)),
        }
    }

    /// A value's type and bytes; `None` when it doesn't exist.
    fn read(sub: &str, name: &str) -> Result<Option<(u32, Vec<u8>)>, String> {
        let Some(key) = open(sub)? else { return Ok(None) };
        let n = wide(name);
        let (mut kind, mut len) = (0u32, 0u32);
        // SAFETY: a size query (null data pointer) with valid out-pointers.
        let r = unsafe { RegQueryValueExW(key.0, n.as_ptr(), std::ptr::null(), &mut kind, std::ptr::null_mut(), &mut len) };
        match r {
            ERROR_SUCCESS => {}
            ERROR_FILE_NOT_FOUND => return Ok(None),
            c => return Err(fail("couldn't read the value", c)),
        }
        let mut buf = vec![0u8; len as usize];
        // SAFETY: `buf` holds `len` bytes, as the size query said.
        let r = unsafe { RegQueryValueExW(key.0, n.as_ptr(), std::ptr::null(), &mut kind, buf.as_mut_ptr(), &mut len) };
        match r {
            ERROR_SUCCESS => {
                buf.truncate(len as usize);
                Ok(Some((kind, buf)))
            }
            ERROR_FILE_NOT_FOUND => Ok(None),
            c => Err(fail("couldn't read the value", c)),
        }
    }

    pub fn read_string(sub: &str, name: &str) -> Result<Option<String>, String> {
        Ok(read(sub, name)?.map(|(_, b)| {
            let w: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).take_while(|&u| u != 0).collect();
            String::from_utf16_lossy(&w)
        }))
    }

    pub fn read_binary(sub: &str, name: &str) -> Result<Option<Vec<u8>>, String> {
        Ok(read(sub, name)?.filter(|(k, _)| *k == REG_BINARY).map(|(_, b)| b))
    }

    pub fn set_string(sub: &str, name: &str, value: &str) -> Result<(), String> {
        let mut h: Hkey = std::ptr::null_mut();
        // SAFETY: valid wide strings and out-pointers; no class, default security.
        let r = unsafe { RegCreateKeyExW(HKEY_CURRENT_USER, wide(sub).as_ptr(), 0, std::ptr::null(), 0, KEY_QUERY_VALUE | KEY_SET_VALUE, std::ptr::null(), &mut h, std::ptr::null_mut()) };
        if r != ERROR_SUCCESS {
            return Err(fail("couldn't open the sign-in list", r));
        }
        let key = Key(h);
        let data = wide(value);
        // SAFETY: `data` is a NUL-terminated UTF-16 string of `len` bytes.
        let r = unsafe { RegSetValueExW(key.0, wide(name).as_ptr(), 0, REG_SZ, data.as_ptr().cast(), (data.len() * 2) as u32) };
        if r != ERROR_SUCCESS {
            return Err(fail("couldn't write the sign-in entry", r));
        }
        Ok(())
    }

    /// Delete a value; already gone (or no key) is fine.
    pub fn delete_value(sub: &str, name: &str) -> Result<(), String> {
        let Some(key) = open(sub)? else { return Ok(()) };
        // SAFETY: an open key and a NUL-terminated wide name.
        match unsafe { RegDeleteValueW(key.0, wide(name).as_ptr()) } {
            ERROR_SUCCESS | ERROR_FILE_NOT_FOUND => Ok(()),
            c => Err(fail("couldn't remove the sign-in entry", c)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dev_build_has_an_entry_of_its_own() {
        assert_eq!(entry_name("co.openhydra.desktop", false), "co.openhydra.desktop");
        assert_eq!(entry_name("co.openhydra.desktop", true), "co.openhydra.desktop.dev");
        assert_eq!(entry_name("co.openhydra.livetest", false), "co.openhydra.livetest");
    }

    // macOS's and Linux's own files, with names Windows doesn't allow (`<>"`; Windows run 10 Dec).
    #[cfg(not(windows))]
    #[test]
    fn the_launch_agent_starts_this_copy_hidden_and_reads_back() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("OpenHydra LiveTest.app/Contents/MacOS/Open & <Hydra>");
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::write(&exe, b"").unwrap();
        let text = launch_agent_plist("co.openhydra.livetest", &exe, "co.openhydra.livetest");
        assert!(text.contains("<key>Label</key>\n\t<string>co.openhydra.livetest</string>"), "{text}");
        assert!(text.contains(&format!("<string>{HIDDEN_ARG}</string>")));
        assert!(text.contains("<key>RunAtLoad</key>\n\t<true/>"));
        assert!(text.contains("<string>Aqua</string>"));
        assert!(!text.contains("KeepAlive"), "quitting the app stays quit");
        assert!(text.contains("Open &amp; &lt;Hydra&gt;"), "the path is escaped");
        assert_eq!(plist_program(&text).as_deref(), Some(exe.to_str().unwrap()));

        // Written to a temp LaunchAgents folder, read back as on; another copy's entry is "elsewhere".
        let plist = dir.path().join("LaunchAgents").join("co.openhydra.livetest.plist");
        assert_eq!(file_state(&plist, &exe, plist_program, |_| false), LoginItem { supported: true, ..Default::default() });
        write_entry(&plist, &text).unwrap();
        assert_eq!(file_state(&plist, &exe, plist_program, |_| false), LoginItem { supported: true, enabled: true, ..Default::default() });
        let off = file_state(&plist, &exe, plist_program, |_| true);
        assert!(!off.enabled && off.disabled_by_system, "{off:?}");
        let other = dir.path().join("Applications/OpenHydra.app/Contents/MacOS/OpenHydra");
        let st = file_state(&plist, &other, plist_program, |_| false);
        assert!(!st.enabled, "{st:?}");
        assert_eq!(st.elsewhere.as_deref(), Some(exe.to_str().unwrap()));
        remove_entry(&plist).unwrap();
        remove_entry(&plist).unwrap();
        assert!(!plist.exists());
        assert!(!file_state(&plist, &exe, plist_program, |_| false).enabled);
    }

    #[test]
    fn launchctl_disabled_list() {
        let out = "\tdisabled services = {\n\t\t\"com.docker.helper\" => enabled\n\t\t\"co.openhydra.desktop\" => disabled\n\t\t\"old.style\" => true\n\t}\n";
        assert!(launchctl_says_disabled(out, "co.openhydra.desktop"));
        assert!(launchctl_says_disabled(out, "old.style"));
        assert!(!launchctl_says_disabled(out, "com.docker.helper"));
        assert!(!launchctl_says_disabled(out, "co.openhydra"), "a prefix isn't the label");
        assert!(!launchctl_says_disabled("", "co.openhydra.desktop"));
    }

    // macOS's and Linux's own files, with names Windows doesn't allow (`<>"`; Windows run 10 Dec).
    #[cfg(not(windows))]
    #[test]
    fn the_autostart_file_starts_this_copy_hidden_and_reads_back() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("Apps/Open Hydra $1 \"x\" 100%/OpenHydra.AppImage");
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::write(&exe, b"").unwrap();
        let text = autostart_entry("OpenHydra", &exe);
        assert!(text.starts_with("[Desktop Entry]\nType=Application\nName=OpenHydra\n"), "{text}");
        assert!(text.contains(&format!("\" {HIDDEN_ARG}\n")), "{text}");
        assert!(text.contains("100%%"), "a % is doubled: {text}");
        assert!(text.contains("\\\\$1") && text.contains("\\\\\"x\\\\\""), "quoting per the spec: {text}");
        assert_eq!(autostart_program(&text).as_deref(), Some(exe.to_str().unwrap()));
        assert!(!autostart_disabled(&text));
        assert!(autostart_disabled(&format!("{text}Hidden=true\n")));
        assert!(autostart_disabled(&text.replace("X-GNOME-Autostart-enabled=true", "X-GNOME-Autostart-enabled=false")));
        // A key in another group doesn't count.
        assert!(!autostart_disabled(&format!("{text}[Desktop Action x]\nHidden=true\n")));

        let file = dir.path().join("config/autostart/co.openhydra.desktop.desktop");
        write_entry(&file, &text).unwrap();
        assert!(file_state(&file, &exe, autostart_program, autostart_disabled).enabled);
        std::fs::write(&file, format!("{text}Hidden=true\n")).unwrap();
        let st = file_state(&file, &exe, autostart_program, autostart_disabled);
        assert!(!st.enabled && st.disabled_by_system);
        remove_entry(&file).unwrap();
        assert!(!file.exists());
        // An unquoted Exec someone wrote by hand.
        assert_eq!(autostart_program("[Desktop Entry]\nExec=/usr/bin/openhydra --hidden\n").as_deref(), Some("/usr/bin/openhydra"));
    }

    #[test]
    fn the_run_value_and_task_managers_switch() {
        let exe = Path::new(r"C:\Users\A B\AppData\Local\OpenHydra\OpenHydra.exe");
        let v = run_value(exe);
        assert_eq!(v, format!("\"{}\" --hidden", exe.to_str().unwrap()));
        assert_eq!(run_value_program(&v).as_deref(), exe.to_str());
        assert_eq!(run_value_program(r"C:\x\a.exe --hidden").as_deref(), Some(r"C:\x\a.exe"));
        assert_eq!(run_value_program("  "), None);
        assert!(startup_approved_disabled(&[3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
        assert!(!startup_approved_disabled(&[2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
        assert!(!startup_approved_disabled(&[6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
        assert!(!startup_approved_disabled(&[]));
    }

    #[test]
    fn an_entry_that_starts_nothing_readable_is_not_this_copy() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("a");
        std::fs::write(&exe, b"").unwrap();
        let f = dir.path().join("x.plist");
        std::fs::write(&f, "<plist><dict></dict></plist>").unwrap();
        let st = file_state(&f, &exe, plist_program, |_| false);
        assert!(st.supported && !st.enabled && st.elsewhere.is_none(), "{st:?}");
        assert!(st.note.as_deref().unwrap().contains("can't read"), "{st:?}");
    }
}
