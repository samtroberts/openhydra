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
        SetEntriesInAclW, SetNamedSecurityInfoW, EXPLICIT_ACCESS_W, NO_MULTIPLE_TRUSTEE, SET_ACCESS, SE_FILE_OBJECT, TRUSTEE_IS_SID, TRUSTEE_IS_USER, TRUSTEE_W,
    };
    use windows_sys::Win32::Security::{
        GetTokenInformation, TokenUser, ACL, DACL_SECURITY_INFORMATION, NO_INHERITANCE, PROTECTED_DACL_SECURITY_INFORMATION, TOKEN_QUERY, TOKEN_USER,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    pub fn current_user_only(path: &Path) -> Result<(), String> {
        let fail = |what: &str, code: u32| format!("restrict {} to this user ({what}: error {code})", path.display());
        // SAFETY: plain Win32 calls on buffers and handles this function owns; each is checked, and
        // everything allocated is freed before returning.
        unsafe {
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
            let r = SetEntriesInAclW(1, &ea, std::ptr::null(), &mut acl);
            if r != 0 {
                return Err(fail("build the access list", r));
            }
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
                return Err(fail("set the access list", r));
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
