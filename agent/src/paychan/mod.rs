//! Paying for inference over a payment channel: x402 `batch-settlement` on Solana.
//!
//! A buyer puts USDC into a channel for one seller, once, on chain. From then on it pays by
//! signing vouchers ("this channel may pay out up to N in all"), with no transaction. The seller
//! claims the newest voucher when it chooses, for many requests at once. The channel is an account
//! of the Solana Foundation's audited payment-channels program; OpenHydra holds no one's money.
//!
//! - [`svm`]: the byte formats (addresses, the channel's address, vouchers, the channel account),
//!   each pinned to the reference implementation by a test.
//! - [`wire`]: the x402 version 2 JSON objects, and the checks that turn a peer's JSON into values
//!   this code will act on (refusals carry the specification's own error codes).
//! - [`ledger`]: keeping count on both sides: a seller accepting vouchers before it serves, a
//!   buyer signing them.
//! - [`tx`]: Solana transactions as bytes: built, signed, and read strictly.
//! - [`program`]: the program's instructions, the buyer's "open" and "top up" transactions, and
//!   the check a seller runs on one before it signs as sponsor.
//! - [`rpc`]: the few calls to a Solana node the flow needs.
//! - [`wallet`]: a Solana keypair file.
//! - [`seller`] and [`buyer`]: each side's desk on its node: opening channels, paying and being
//!   paid after each answer, claiming, closing, and saving what was counted.
//!
//! Wired into serving: a provider started with `--channel-rpc` sells its priced answers through a
//! [`seller::Seller`] (the provider's payment-channel messages and its minute round), and a
//! gateway pays them through a [`buyer::Buyer`], by a voucher in each answer's co-signed receipt.
//! Off by default; devnet by default. Run end to end against the real program on a private test
//! chain with mainnet's program bytes (`chain_test` and `chain_test_seller`, ignored unless a test
//! node is given) and on public devnet (23 Dec 2026).

pub mod buyer;
pub mod ledger;
pub mod pin;
pub mod program;
pub mod rpc;
pub mod seller;
pub mod svm;
pub mod tx;
pub mod wallet;
pub mod wire;

#[cfg(test)]
pub(crate) mod chain_test;
#[cfg(test)]
pub(crate) mod chain_test_seller;
#[cfg(test)]
mod chain_test_r6;

/// What runs as the agent exits (fix round 4, N7: a seller saves what billing changed since its last
/// save).
type ExitHook = Box<dyn Fn() + Send + Sync>;
static EXIT_HOOKS: std::sync::Mutex<Vec<ExitHook>> = std::sync::Mutex::new(Vec::new());

/// Run `hook` as the agent exits ([`run_exit_hooks`]).
pub fn at_exit(hook: ExitHook) {
    EXIT_HOOKS.lock().unwrap_or_else(|e| e.into_inner()).push(hook);
}

/// Run every hook given to [`at_exit`], once each (the agent's exit calls it).
pub fn run_exit_hooks() {
    let hooks = std::mem::take(&mut *EXIT_HOOKS.lock().unwrap_or_else(|e| e.into_inner()));
    for hook in hooks {
        hook();
    }
}

/// Write a channel state file so that a crash or power loss leaves either the old file or the new
/// one, never a part (L5, review 24 Dec): the text goes to `<path>.tmp`, which is flushed to disk
/// (`sync_all`: `fsync`, `F_FULLFSYNC` on Apple systems, `FlushFileBuffers` on Windows) before it is
/// renamed over `path`. Then the rename itself is made durable: on Unix by flushing the folder (`.`
/// for a bare file name), on Windows by renaming with `MOVEFILE_WRITE_THROUGH`, which returns only
/// once the move is on disk (fix round 3). Every buyer and seller state file, and the app's split of
/// older ones, is written through this.
pub fn write_state_file(path: &std::path::Path, text: &str) -> std::io::Result<()> {
    use std::io::Write;
    let tmp = path.with_extension("tmp");
    {
        // P4-5 (devnet run, 24 Dec): this user's alone on Unix (0600), from the first byte, and also
        // when a temporary file is left over from before (its mode is set again). The rename keeps
        // it. On Windows the file takes its folder's access list, as before.
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        let mut f = o.open(&tmp)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            f.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        }
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
    }
    rename_durably(&tmp, path)?;
    #[cfg(unix)]
    {
        let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
        // Best effort: a folder that can't be opened for this (some file systems) isn't an error.
        if let Ok(d) = std::fs::File::open(dir) {
            let _ = d.sync_all();
        }
    }
    #[cfg(test)]
    testing::SYNCED.with(|s| s.borrow_mut().push(path.to_path_buf()));
    Ok(())
}

/// Rename `from` over `to`. On Windows with `MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH`
/// (std's rename has no write-through), through `MoveFileExW` in kernel32, which std links already.
#[cfg(windows)]
fn rename_durably(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
    // N14 (fix round 4): a path over MAX_PATH in its verbatim form (`\\?\`), as std's own rename
    // does, made absolute first (a verbatim path isn't normalized).
    let wide = |p: &std::path::Path| -> std::io::Result<Vec<u16>> {
        let abs = std::path::absolute(p)?;
        Ok(verbatim_if_long(abs.as_os_str().encode_wide().collect()).into_iter().chain(std::iter::once(0)).collect())
    };
    let (from, to) = (wide(from)?, wide(to)?);
    // SAFETY: both are NUL-terminated UTF-16 strings that outlive the call.
    if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) } != 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// N14 (fix round 4): `path` (UTF-16, no terminating NUL) in its verbatim form when it is long
/// enough for Windows' `MAX_PATH` limit to refuse it (248 units or more: the limit is 260 with the
/// NUL, and 248 for a folder): `C:\…` → `\\?\C:\…`, `\\server\share\…` → `\\?\UNC\server\share\…`,
/// forward slashes turned back. A path already verbatim or device (`\\?\`, `\\.\`), a short one,
/// or a relative one is returned as it is.
#[cfg_attr(not(windows), allow(dead_code))]
fn verbatim_if_long(path: Vec<u16>) -> Vec<u16> {
    const LONG: usize = 248;
    let (bs, fs, q, dot, colon) = (u16::from(b'\\'), u16::from(b'/'), u16::from(b'?'), u16::from(b'.'), u16::from(b':'));
    if path.len() < LONG {
        return path;
    }
    let sep = |c: u16| c == bs || c == fs;
    if path.len() >= 4 && sep(path[0]) && sep(path[1]) && (path[2] == q || path[2] == dot) && sep(path[3]) {
        return path;
    }
    let turned = |p: &[u16]| -> Vec<u16> { p.iter().map(|c| if *c == fs { bs } else { *c }).collect() };
    let prefix: Vec<u16> = "\\\\?\\".encode_utf16().collect();
    let is_letter = |c: u16| (u16::from(b'A')..=u16::from(b'Z')).contains(&c) || (u16::from(b'a')..=u16::from(b'z')).contains(&c);
    if path.len() >= 3 && is_letter(path[0]) && path[1] == colon && sep(path[2]) {
        return prefix.into_iter().chain(turned(&path)).collect();
    }
    if path.len() >= 3 && sep(path[0]) && sep(path[1]) && !sep(path[2]) {
        let unc: Vec<u16> = "UNC\\".encode_utf16().collect();
        return prefix.into_iter().chain(unc).chain(turned(&path[2..])).collect();
    }
    path
}

#[cfg(not(windows))]
fn rename_durably(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
    std::fs::rename(from, to)
}

#[cfg(test)]
mod write_tests {
    /// L5: a state file written twice holds the second text, with no temporary file left beside it
    /// (on Windows through `MoveFileExW` over an existing file).
    #[test]
    fn a_state_file_is_replaced_whole_and_leaves_no_temporary_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("channels.json");
        super::write_state_file(&path, "one").unwrap();
        super::write_state_file(&path, "two").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "two");
        assert!(!path.with_extension("tmp").exists());
    }

    /// P4-5 (devnet run, 24 Dec): a channel state file is this user's alone (`0600`), whatever the
    /// umask, also when it replaces one that was readable by others, and its temporary file too.
    #[cfg(unix)]
    #[test]
    fn a_state_file_is_this_users_alone() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("channels-gateway-devnet.json");
        let mode = |p: &std::path::Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        super::write_state_file(&path, "one").unwrap();
        assert_eq!(mode(&path), 0o600, "a new file");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        std::fs::write(path.with_extension("tmp"), "left over").unwrap();
        std::fs::set_permissions(path.with_extension("tmp"), std::fs::Permissions::from_mode(0o644)).unwrap();
        super::write_state_file(&path, "two").unwrap();
        assert_eq!((std::fs::read_to_string(&path).unwrap().as_str(), mode(&path)), ("two", 0o600), "one written over a 0644 file and a 0644 temporary file");
    }

    /// N14 (fix round 4): a long path is renamed in its verbatim form, as std's rename would; short,
    /// relative and already verbatim ones are left as they are.
    #[test]
    fn a_long_state_path_takes_the_verbatim_prefix() {
        let w = |s: &str| -> Vec<u16> { s.encode_utf16().collect() };
        let back = |v: Vec<u16>| String::from_utf16(&v).unwrap();
        let long = format!("C:/Users/someone/{}/channels.json", "d".repeat(260));
        assert_eq!(back(super::verbatim_if_long(w(&long))), format!(r"\\?\C:\Users\someone\{}\channels.json", "d".repeat(260)));
        let unc = format!(r"\\server\share\{}", "d".repeat(260));
        assert_eq!(back(super::verbatim_if_long(w(&unc))), format!(r"\\?\UNC\server\share\{}", "d".repeat(260)));
        for same in [r"C:\short\channels.json".to_string(), format!(r"\\?\C:\{}", "d".repeat(260)), format!(r"\\.\pipe\{}", "d".repeat(260)), format!("relative\\{}", "d".repeat(260))] {
            assert_eq!(back(super::verbatim_if_long(w(&same))), same);
        }
    }

    /// N14 (fix round 4): a state file at a path longer than MAX_PATH is written (on Windows through
    /// the verbatim form; elsewhere as ever).
    #[test]
    fn a_state_file_at_a_long_path_is_written() {
        let dir = tempfile::tempdir().unwrap();
        let mut deep = dir.path().to_path_buf();
        for i in 0..6 {
            deep.push(format!("{i}{}", "d".repeat(45)));
        }
        if std::fs::create_dir_all(&deep).is_err() {
            return; // a file system that takes no such path at all
        }
        let path = deep.join("channels-provider-devnet.json");
        assert!(path.as_os_str().len() > 260);
        super::write_state_file(&path, "one").unwrap();
        super::write_state_file(&path, "two").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "two");
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use std::cell::RefCell;
    use std::path::PathBuf;

    thread_local! {
        /// The state files this thread wrote through [`super::write_state_file`] (flushed, then renamed).
        pub static SYNCED: RefCell<Vec<PathBuf>> = const { RefCell::new(Vec::new()) };
    }

    /// Take the list of state files written (and flushed) on this thread so far.
    pub fn take_synced() -> Vec<PathBuf> {
        SYNCED.with(|s| std::mem::take(&mut *s.borrow_mut()))
    }
}
