//! Handing a magnet link to the torrent app the person has (Models › Discover, contract
//! `discover-contract.md` item 5). Only a link that passed
//! [`openhydra_agent::discover::check_magnet`] can be given: the functions here take that type, and
//! the page never sends one. `open_external` stays web and mail only.
//!
//! "No torrent app" is said only when the system says no program opens such links.

use openhydra_agent::discover::Magnet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opened {
    Opened,
    /// The system says no program is registered for magnet links.
    NoApp,
    /// It was asked and didn't; why isn't known.
    Failed,
}

/// What macOS's `open` said: only its own "no application" words (or the Launch Services code for
/// them, kLSApplicationNotFoundErr) mean none is registered.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn mac_outcome(success: bool, stderr: &str) -> Opened {
    if success {
        Opened::Opened
    } else if stderr.contains("No application knows how to open") || stderr.contains("-10814") {
        Opened::NoApp
    } else {
        Opened::Failed
    }
}

/// What `xdg-mime query default x-scheme-handler/magnet` said: `Some(false)` only when it ran and
/// named nothing. `None`: it can't tell (not installed, or it failed).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn xdg_has_handler(success: bool, stdout: &str) -> Option<bool> {
    success.then(|| !stdout.trim().is_empty())
}

/// What Windows said to "which command" and "which program id" for the `magnet` scheme: none is
/// registered only when both answers are its "no association" (a Store app has a program id and no
/// command).
#[cfg_attr(not(windows), allow(dead_code))]
fn windows_has_handler(command: i32, prog_id: i32) -> bool {
    const ERROR_NO_ASSOCIATION: i32 = 0x8007_0483u32 as i32;
    !(command == ERROR_NO_ASSOCIATION && prog_id == ERROR_NO_ASSOCIATION)
}

/// Open `m` in the person's torrent app. Blocking (a few seconds at most): never on the main thread.
#[cfg(target_os = "macos")]
pub fn open(m: &Magnet) -> Opened {
    match crate::proc::command("open").arg(m.as_str()).output() {
        Ok(o) => mac_outcome(o.status.success(), &String::from_utf8_lossy(&o.stderr)),
        Err(_) => Opened::Failed,
    }
}

#[cfg(target_os = "windows")]
pub fn open(m: &Magnet) -> Opened {
    #[link(name = "shlwapi")]
    extern "system" {
        fn AssocQueryStringW(flags: u32, what: i32, assoc: *const u16, extra: *const u16, out: *mut u16, len: *mut u32) -> i32;
    }
    const ASSOCF_IS_PROTOCOL: u32 = 0x1000;
    const ASSOCSTR_COMMAND: i32 = 1;
    const ASSOCSTR_PROGID: i32 = 20;
    let scheme: Vec<u16> = "magnet".encode_utf16().chain(std::iter::once(0)).collect();
    let ask = |what: i32| {
        let mut len = 0u32;
        // SAFETY: a NUL-terminated wide string, a null buffer (a size query) and a valid out-pointer.
        unsafe { AssocQueryStringW(ASSOCF_IS_PROTOCOL, what, scheme.as_ptr(), std::ptr::null(), std::ptr::null_mut(), &mut len) }
    };
    if !windows_has_handler(ask(ASSOCSTR_COMMAND), ask(ASSOCSTR_PROGID)) {
        return Opened::NoApp;
    }
    // As `open_external` opens a web address.
    match crate::proc::command("rundll32").args(["url.dll,FileProtocolHandler", m.as_str()]).status() {
        Ok(s) if s.success() => Opened::Opened,
        _ => Opened::Failed,
    }
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub fn open(m: &Magnet) -> Opened {
    let has = crate::proc::command("xdg-mime")
        .args(["query", "default", "x-scheme-handler/magnet"])
        .output()
        .ok()
        .and_then(|o| xdg_has_handler(o.status.success(), &String::from_utf8_lossy(&o.stdout)));
    if has == Some(false) {
        return Opened::NoApp;
    }
    let Ok(mut child) = crate::proc::command("xdg-open").arg(m.as_str()).spawn() else { return Opened::Failed };
    // xdg-open may stay until the program it started ends: one still running after a moment opened it.
    for _ in 0..25 {
        match child.try_wait() {
            Ok(Some(s)) => return if s.success() { Opened::Opened } else { Opened::Failed },
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(200)),
            Err(_) => return Opened::Failed,
        }
    }
    std::thread::spawn(move || child.wait());
    Opened::Opened
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_torrent_app_is_said_only_when_the_system_says_so() {
        // What `open` wrote on macOS 26 for a scheme nothing opens (16 Dec 2026).
        let none = "No application knows how to open URL ohnosuchscheme1216:test (Error Domain=NSOSStatusErrorDomain Code=-10814 \"kLSApplicationNotFoundErr: E.g. no application claims the file\" UserInfo={_LSLine=1973}).";
        assert_eq!(mac_outcome(false, none), Opened::NoApp);
        assert_eq!(mac_outcome(false, "The application cannot be opened for an unexpected reason, error=Code=-600"), Opened::Failed);
        assert_eq!(mac_outcome(false, ""), Opened::Failed);
        assert_eq!(mac_outcome(true, ""), Opened::Opened);

        assert_eq!(xdg_has_handler(true, "\n"), Some(false));
        assert_eq!(xdg_has_handler(true, "org.qbittorrent.qBittorrent.desktop\n"), Some(true));
        assert_eq!(xdg_has_handler(false, ""), None, "it couldn't tell");

        const NO_ASSOCIATION: i32 = 0x8007_0483u32 as i32;
        assert!(!windows_has_handler(NO_ASSOCIATION, NO_ASSOCIATION));
        assert!(windows_has_handler(1, 1), "S_FALSE: the size of a command");
        assert!(windows_has_handler(NO_ASSOCIATION, 1), "a Store app");
        assert!(windows_has_handler(0x8000_4005u32 as i32, NO_ASSOCIATION), "an error isn't an answer");
    }
}
