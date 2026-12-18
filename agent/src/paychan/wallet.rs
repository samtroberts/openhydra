//! A Solana wallet key, read from a keypair file: the JSON array of 64 numbers `solana-keygen`
//! writes (the 32-byte secret, then the 32-byte public key).
//!
//! A buyer's wallet holds the tokens it deposits into channels and signs its open and top-up
//! transactions. A seller's wallet pays the fees and rent of the transactions it sponsors, sits in
//! the channel's payee seat, and claims. The file is read once; the key is never written out or
//! printed (its `Debug` shows only the address).

use std::path::Path;

use ed25519_dalek::SigningKey;

use super::svm::Address;

/// The largest keypair file read (a 64-number JSON array is well under 300 bytes).
const MAX_FILE_BYTES: u64 = 4_096;

/// A wallet's signing key.
pub struct Wallet {
    key: SigningKey,
}

impl std::fmt::Debug for Wallet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Wallet({})", self.address())
    }
}

impl Wallet {
    /// Read a keypair file. Refused unless it is exactly 64 bytes as a JSON array whose second
    /// half is the public key of its first.
    pub fn load(path: &Path) -> Result<Wallet, String> {
        let len = std::fs::metadata(path).map_err(|e| format!("can't read the wallet file {}: {e}", path.display()))?.len();
        if len > MAX_FILE_BYTES {
            return Err(format!("{} is too large to be a Solana keypair file", path.display()));
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("can't read the wallet file {}: {e}", path.display()))?;
        Wallet::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// [`Self::load`], from the file's text.
    pub fn parse(text: &str) -> Result<Wallet, String> {
        let bytes: Vec<u8> = serde_json::from_str(text.trim()).map_err(|_| "not a Solana keypair file (a JSON array of 64 numbers from 0 to 255)".to_string())?;
        let bytes: [u8; 64] = bytes.try_into().map_err(|_| "a Solana keypair file holds exactly 64 numbers".to_string())?;
        let key = SigningKey::from_keypair_bytes(&bytes).map_err(|_| "the keypair's public half isn't its secret's".to_string())?;
        Ok(Wallet { key })
    }

    /// A wallet from a key in hand (tests, and a node's own key where it is the wallet).
    pub fn from_key(key: SigningKey) -> Wallet {
        Wallet { key }
    }

    pub fn address(&self) -> Address {
        Address::from_key(&self.key.verifying_key())
    }

    pub fn key(&self) -> &SigningKey {
        &self.key
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_keypair_file_is_read_as_solana_keygen_writes_it() {
        let key = SigningKey::from_bytes(&[3; 32]);
        let file = serde_json::to_string(&key.to_keypair_bytes().to_vec()).unwrap();
        let wallet = Wallet::parse(&file).unwrap();
        assert_eq!(wallet.address(), Address::from_key(&key.verifying_key()));
        assert!(!format!("{wallet:?}").contains(&file[1..20]), "the key isn't printed");
        // Not 64 numbers, a number past 255, a public half that isn't the secret's, not JSON.
        let mut wrong = key.to_keypair_bytes();
        wrong[63] ^= 1;
        for bad in ["[1,2,3]".to_string(), file.replace('[', "[256,"), serde_json::to_string(&wrong.to_vec()).unwrap(), "secret".into()] {
            assert!(Wallet::parse(&bad).is_err(), "{bad}");
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("id.json");
        std::fs::write(&path, &file).unwrap();
        assert_eq!(Wallet::load(&path).unwrap().address(), wallet.address());
        std::fs::write(&path, vec![b' '; 5_000]).unwrap();
        assert!(Wallet::load(&path).unwrap_err().contains("too large"));
    }
}
