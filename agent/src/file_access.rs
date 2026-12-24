// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Files only this user may read (fix plan I, D10): swarm records (they hold the swarm's keys and
//! secret), the desktop's identity keys and swarm backups. On Unix they are made `0600` from
//! creation; on Windows the file's access list is replaced by one entry, the current user with full
//! access, inheritance from the folder cut.

use std::path::Path;

/// Write `bytes` to `path` as this user's file only, from the first byte (a temporary file beside it,
/// made owner-only before anything is written, then renamed into place).
pub fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(format!(".{}-{nanos}.tmp", std::process::id()));
    let tmp = path.with_file_name(name);
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    // Windows (fix round 4, N13): the new file is opened shared with no one (`share_mode(0)`), so
    // no other handle can be opened on it before its access list is cut down through this handle
    // (`WRITE_DAC`); once it is closed, only this user may open it.
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const GENERIC_READ: u32 = 0x8000_0000;
        const GENERIC_WRITE: u32 = 0x4000_0000;
        const WRITE_DAC: u32 = 0x0004_0000;
        o.share_mode(0).access_mode(GENERIC_READ | GENERIC_WRITE | WRITE_DAC);
    }
    let written = (|| {
        let mut f = o.open(&tmp)?;
        // Windows: the access list is cut down before any byte goes in, on the handle only this
        // process holds.
        #[cfg(windows)]
        windows_acl::current_user_only_handle(&f, &tmp).map_err(std::io::Error::other)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// Let only the current user read or write `path`. Unix: `0600`. Windows: an access list with the
/// current user alone.
pub fn restrict_to_user(path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).map_err(|e| format!("restrict {}: {e}", path.display()))
    }
    #[cfg(windows)]
    {
        windows_acl::current_user_only(path)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        Ok(())
    }
}

#[cfg(windows)]
mod windows_acl {
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use windows_sys::Win32::Foundation::{CloseHandle, LocalFree, GENERIC_ALL, HANDLE};
    use windows_sys::Win32::Security::Authorization::{
        SetEntriesInAclW, SetNamedSecurityInfoW, SetSecurityInfo, EXPLICIT_ACCESS_W, NO_MULTIPLE_TRUSTEE, SET_ACCESS, SE_FILE_OBJECT, TRUSTEE_IS_SID, TRUSTEE_IS_USER, TRUSTEE_W,
    };
    use windows_sys::Win32::Security::{
        GetTokenInformation, TokenUser, ACL, DACL_SECURITY_INFORMATION, NO_INHERITANCE, PROTECTED_DACL_SECURITY_INFORMATION, TOKEN_QUERY, TOKEN_USER,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    /// The access list "the current user, full access", built for `path` (named in errors). The
    /// caller frees it with `LocalFree`.
    unsafe fn user_only_acl(path: &Path) -> Result<*mut ACL, String> {
        let fail = |what: &str, code: u32| format!("restrict {} to this user ({what}: error {code})", path.display());
        let mut token: HANDLE = std::ptr::null_mut();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 {
            return Err(fail("open the process token", windows_sys::Win32::Foundation::GetLastError()));
        }
        let mut len = 0u32;
        GetTokenInformation(token, TokenUser, std::ptr::null_mut(), 0, &mut len);
        let mut buf = vec![0u8; len as usize];
        let ok = GetTokenInformation(token, TokenUser, buf.as_mut_ptr().cast(), len, &mut len);
        CloseHandle(token);
        if ok == 0 {
            return Err(fail("read the current user", windows_sys::Win32::Foundation::GetLastError()));
        }
        let user = &*(buf.as_ptr() as *const TOKEN_USER);
        let ea = EXPLICIT_ACCESS_W {
            grfAccessPermissions: GENERIC_ALL,
            grfAccessMode: SET_ACCESS,
            grfInheritance: NO_INHERITANCE,
            Trustee: TRUSTEE_W {
                pMultipleTrustee: std::ptr::null_mut(),
                MultipleTrusteeOperation: NO_MULTIPLE_TRUSTEE,
                TrusteeForm: TRUSTEE_IS_SID,
                TrusteeType: TRUSTEE_IS_USER,
                ptstrName: user.User.Sid as *mut u16,
            },
        };
        let mut acl: *mut ACL = std::ptr::null_mut();
        // The SID is copied into the new list, so `buf` may go after this.
        let r = SetEntriesInAclW(1, &ea, std::ptr::null(), &mut acl);
        if r != 0 {
            return Err(fail("build the access list", r));
        }
        Ok(acl)
    }

    pub fn current_user_only(path: &Path) -> Result<(), String> {
        // SAFETY: plain Win32 calls on buffers and handles this function owns; each is checked, and
        // everything allocated is freed before returning.
        unsafe {
            let acl = user_only_acl(path)?;
            let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
            let r = SetNamedSecurityInfoW(
                wide.as_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                acl,
                std::ptr::null(),
            );
            LocalFree(acl.cast());
            if r != 0 {
                return Err(format!("restrict {} to this user (set the access list: error {r})", path.display()));
            }
            Ok(())
        }
    }

    /// [`current_user_only`] through an open handle on the file (opened with `WRITE_DAC`), so a file
    /// opened shared with no one is cut down before anyone else can open it (fix round 4, N13).
    pub fn current_user_only_handle(file: &std::fs::File, path: &Path) -> Result<(), String> {
        use std::os::windows::io::AsRawHandle;
        // SAFETY: as in `current_user_only`; the handle is the open file's, valid for the call.
        unsafe {
            let acl = user_only_acl(path)?;
            let r = SetSecurityInfo(
                file.as_raw_handle() as HANDLE,
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                acl,
                std::ptr::null(),
            );
            LocalFree(acl.cast());
            if r != 0 {
                return Err(format!("restrict {} to this user (set the access list: error {r})", path.display()));
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Linux confirm run 11 Dec (B2): every data-folder file the agent writes is this user's only
    /// from the first byte, under a permissive umask too (it came out 0664 under umask 002).
    #[cfg(unix)]
    #[test]
    fn data_folder_files_are_written_owner_only_under_a_permissive_umask() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        // SAFETY: umask only changes this process's file-creation mask; restored below.
        let old = unsafe { libc::umask(0o002) };
        let cards = dir.path().join("cards.json");
        let r1 = crate::cards::add_card(&cards, &crate::Card::new_unsigned("p", "m", 1, u64::MAX));
        let prefs = crate::cards::set_card_fallback(&cards, "m", Some(crate::cards::CardFallback::Never));
        let found = dir.path().join("model-sources.json");
        let r3 = crate::source_links::write_file(&found, &[("ollama".to_string(), [("m".to_string(), "ollama:library/m@1".to_string())].into())].into());
        let policy = dir.path().join("share-policy.json");
        let r4 = crate::SharePolicy::share_all().write_atomic(&policy);
        let plain = dir.path().join("plain.json");
        let r5 = write_private(&plain, b"{}");
        unsafe { libc::umask(old) };
        r1.unwrap();
        prefs.unwrap();
        r3.unwrap();
        r4.unwrap();
        r5.unwrap();
        for f in [cards.clone(), crate::cards::prefs_path(&cards), found, policy, plain] {
            assert_eq!(std::fs::metadata(&f).unwrap().permissions().mode() & 0o777, 0o600, "{}", f.display());
        }
    }

    /// N13 (fix round 4): on Windows a private file is made through a handle shared with no one and
    /// cut down to this user on that handle before its first byte; written again, it is replaced
    /// whole, and its owner can read it.
    #[test]
    fn a_private_file_is_written_and_written_again() {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("channel-rpc.txt");
        write_private(&f, b"https://one.example").unwrap();
        write_private(&f, b"https://two.example").unwrap();
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "https://two.example");
        assert_eq!(std::fs::read_dir(d.path()).unwrap().count(), 1, "no temporary file left");
    }

    /// Fix plan I (D10): the file ends up readable by this user only (Unix: no group or other bits;
    /// Windows: the call succeeds, and the file stays readable by its owner).
    #[test]
    fn a_restricted_file_is_this_users_only() {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("secret.json");
        std::fs::write(&f, "{}").unwrap();
        restrict_to_user(&f).unwrap();
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "{}", "still the owner's to read");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&f).unwrap().permissions().mode() & 0o777, 0o600);
        }
    }
}
