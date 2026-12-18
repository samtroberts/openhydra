//! Solana transactions, as bytes: building one from instructions, signing it, and reading one a
//! peer sent.
//!
//! Only what the payment-channel flow needs: version-0 messages with no address lookup tables
//! (what the specification has clients build), and legacy messages for reading. Reading is strict:
//! truncated data, trailing bytes, an index out of range or a non-minimal length are all refused,
//! because a provider puts its own signature (and so its own SOL) on what it reads here.

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};

use super::svm::Address;

/// The most a legacy or version-0 transaction may be, in bytes (one network packet).
pub const MAX_TRANSACTION_BYTES: usize = 1232;

/// One account an instruction touches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AccountMeta {
    pub key: Address,
    pub signer: bool,
    pub writable: bool,
}

impl AccountMeta {
    pub fn readonly(key: Address) -> AccountMeta {
        AccountMeta { key, signer: false, writable: false }
    }
    pub fn writable(key: Address) -> AccountMeta {
        AccountMeta { key, signer: false, writable: true }
    }
    pub fn signer(key: Address) -> AccountMeta {
        AccountMeta { key, signer: true, writable: false }
    }
    pub fn writable_signer(key: Address) -> AccountMeta {
        AccountMeta { key, signer: true, writable: true }
    }
}

/// A call to a program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instruction {
    pub program: Address,
    pub accounts: Vec<AccountMeta>,
    pub data: Vec<u8>,
}

/// An instruction inside a message: indices into the message's account keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Compiled {
    pub program_index: u8,
    pub accounts: Vec<u8>,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Version {
    Legacy,
    V0,
}

/// A transaction's message: what the signatures cover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub version: Version,
    pub required_signatures: u8,
    pub readonly_signed: u8,
    pub readonly_unsigned: u8,
    /// Signers first (the fee payer first of all, writable before read-only), then the rest
    /// (writable before read-only).
    pub keys: Vec<Address>,
    pub recent_blockhash: [u8; 32],
    pub instructions: Vec<Compiled>,
    /// How many address-table lookups a version-0 message carries. This code builds none and
    /// reads their count only to refuse them.
    pub lookups: usize,
}

fn put_len(out: &mut Vec<u8>, mut n: usize) {
    debug_assert!(n <= 0xffff);
    loop {
        let byte = (n & 0x7f) as u8;
        n >>= 7;
        if n == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// A reader over bytes that refuses to run past the end.
struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.data.len()).ok_or("the transaction is cut short")?;
        let out = &self.data[self.at..end];
        self.at = end;
        Ok(out)
    }
    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    /// Solana's compact length: 7 bits a byte, at most 3 bytes, at most 65535, and no longer than needed.
    fn len(&mut self) -> Result<usize, String> {
        let mut n = 0usize;
        for i in 0..3 {
            let b = self.byte()?;
            n |= usize::from(b & 0x7f) << (7 * i);
            if b & 0x80 == 0 {
                if i > 0 && b == 0 {
                    return Err("a length in the transaction is written longer than it needs to be".into());
                }
                return if n <= 0xffff { Ok(n) } else { Err("a length in the transaction is too large".into()) };
            }
        }
        Err("a length in the transaction is too long".into())
    }
    fn key(&mut self) -> Result<Address, String> {
        Ok(Address(self.take(32)?.try_into().expect("32 bytes")))
    }
}

impl Message {
    /// Compile instructions into a version-0 message paid for by `fee_payer`. Each account appears
    /// once, with the widest privileges any instruction asks for it.
    pub fn compile(fee_payer: &Address, instructions: &[Instruction], recent_blockhash: [u8; 32]) -> Result<Message, String> {
        // (key, signer, writable), the fee payer first.
        let mut metas: Vec<(Address, bool, bool)> = vec![(*fee_payer, true, true)];
        let mut note = |key: Address, signer: bool, writable: bool| match metas.iter_mut().find(|m| m.0 == key) {
            Some(m) => {
                m.1 |= signer;
                m.2 |= writable;
            }
            None => metas.push((key, signer, writable)),
        };
        for ix in instructions {
            for a in &ix.accounts {
                note(a.key, a.signer, a.writable);
            }
            note(ix.program, false, false);
        }
        let payer = metas.remove(0);
        // Within each class, by address: a fixed order whoever builds the message.
        metas.sort_by_key(|m| m.0);
        let class = |want_signer: bool, want_writable: bool| metas.iter().filter(move |m| m.1 == want_signer && m.2 == want_writable).map(|m| m.0);
        let mut keys = vec![payer.0];
        keys.extend(class(true, true));
        let writable_signers = keys.len();
        keys.extend(class(true, false));
        let signers = keys.len();
        keys.extend(class(false, true));
        let before_readonly = keys.len();
        keys.extend(class(false, false));
        if keys.len() > 256 || signers > 255 {
            return Err("too many accounts for one transaction".into());
        }
        let index = |key: &Address| keys.iter().position(|k| k == key).expect("every key was noted") as u8;
        let compiled = instructions.iter().map(|ix| Compiled { program_index: index(&ix.program), accounts: ix.accounts.iter().map(|a| index(&a.key)).collect(), data: ix.data.clone() }).collect();
        Ok(Message {
            version: Version::V0,
            required_signatures: signers as u8,
            readonly_signed: (signers - writable_signers) as u8,
            readonly_unsigned: (keys.len() - before_readonly) as u8,
            keys,
            recent_blockhash,
            instructions: compiled,
            lookups: 0,
        })
    }

    /// The bytes the signatures cover.
    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        if self.version == Version::V0 {
            out.push(0x80);
        }
        out.extend_from_slice(&[self.required_signatures, self.readonly_signed, self.readonly_unsigned]);
        put_len(&mut out, self.keys.len());
        for k in &self.keys {
            out.extend_from_slice(&k.0);
        }
        out.extend_from_slice(&self.recent_blockhash);
        put_len(&mut out, self.instructions.len());
        for ix in &self.instructions {
            out.push(ix.program_index);
            put_len(&mut out, ix.accounts.len());
            out.extend_from_slice(&ix.accounts);
            put_len(&mut out, ix.data.len());
            out.extend_from_slice(&ix.data);
        }
        if self.version == Version::V0 {
            put_len(&mut out, 0);
        }
        out
    }

    fn read(r: &mut Reader<'_>) -> Result<Message, String> {
        let first = r.byte()?;
        let (version, required_signatures) = if first & 0x80 != 0 {
            if first != 0x80 {
                return Err(format!("transaction version {} isn't supported", first & 0x7f));
            }
            (Version::V0, r.byte()?)
        } else {
            (Version::Legacy, first)
        };
        let (readonly_signed, readonly_unsigned) = (r.byte()?, r.byte()?);
        let n_keys = r.len()?;
        if n_keys == 0 || n_keys > 256 {
            return Err("the transaction names no accounts, or too many".into());
        }
        let keys: Vec<Address> = (0..n_keys).map(|_| r.key()).collect::<Result<_, _>>()?;
        for (i, k) in keys.iter().enumerate() {
            if keys[..i].contains(k) {
                return Err("the transaction names an account twice".into());
            }
        }
        let signers = usize::from(required_signatures);
        if signers == 0 || signers > n_keys || usize::from(readonly_signed) >= signers || usize::from(readonly_unsigned) > n_keys - signers {
            return Err("the transaction's header doesn't fit its accounts".into());
        }
        let recent_blockhash: [u8; 32] = r.take(32)?.try_into().expect("32 bytes");
        let n_ix = r.len()?;
        let mut instructions = Vec::with_capacity(n_ix.min(64));
        for _ in 0..n_ix {
            let program_index = r.byte()?;
            let n_acc = r.len()?;
            let accounts = r.take(n_acc)?.to_vec();
            let n_data = r.len()?;
            let data = r.take(n_data)?.to_vec();
            if usize::from(program_index) >= n_keys || accounts.iter().any(|a| usize::from(*a) >= n_keys) {
                return Err("an instruction points at an account the transaction doesn't name".into());
            }
            instructions.push(Compiled { program_index, accounts, data });
        }
        let mut lookups = 0;
        if version == Version::V0 {
            lookups = r.len()?;
            for _ in 0..lookups {
                r.key()?;
                let w = r.len()?;
                r.take(w)?;
                let ro = r.len()?;
                r.take(ro)?;
            }
        }
        Ok(Message { version, required_signatures, readonly_signed, readonly_unsigned, keys, recent_blockhash, instructions, lookups })
    }

    pub fn is_signer(&self, index: usize) -> bool {
        index < usize::from(self.required_signatures)
    }
    pub fn is_writable(&self, index: usize) -> bool {
        let signers = usize::from(self.required_signatures);
        if index < signers {
            index < signers - usize::from(self.readonly_signed)
        } else {
            index < self.keys.len() - usize::from(self.readonly_unsigned)
        }
    }
    /// The account that pays the network fee.
    pub fn fee_payer(&self) -> &Address {
        &self.keys[0]
    }
    /// The accounts that must sign.
    pub fn signers(&self) -> &[Address] {
        &self.keys[..usize::from(self.required_signatures)]
    }
    /// An instruction with its indices resolved: the program, and each account with the
    /// privileges the message gives it.
    pub fn instruction(&self, i: usize) -> Instruction {
        let ix = &self.instructions[i];
        Instruction {
            program: self.keys[usize::from(ix.program_index)],
            accounts: ix.accounts.iter().map(|a| usize::from(*a)).map(|a| AccountMeta { key: self.keys[a], signer: self.is_signer(a), writable: self.is_writable(a) }).collect(),
            data: ix.data.clone(),
        }
    }
}

/// A message and the signatures on it (all zero where a signer hasn't signed yet).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transaction {
    pub signatures: Vec<[u8; 64]>,
    pub message: Message,
}

impl Transaction {
    pub fn unsigned(message: Message) -> Transaction {
        Transaction { signatures: vec![[0u8; 64]; usize::from(message.required_signatures)], message }
    }

    /// Put `key`'s signature in its place. Refused when the message doesn't ask this key to sign.
    pub fn sign(&mut self, key: &SigningKey) -> Result<(), String> {
        let who = Address::from_key(&key.verifying_key());
        let slot = self.message.signers().iter().position(|s| *s == who).ok_or("that key isn't one of the transaction's signers")?;
        self.signatures[slot] = key.sign(&self.message.serialize()).to_bytes();
        Ok(())
    }

    /// Whether `who`'s place holds its valid signature over the message.
    pub fn signed_by(&self, who: &Address) -> bool {
        // A message read with address tables isn't written back the same by this code (it builds
        // none), so a signature over it can't be checked here: it counts as unsigned.
        if self.message.lookups != 0 {
            return false;
        }
        let Some(slot) = self.message.signers().iter().position(|s| s == who) else { return false };
        let Ok(key) = VerifyingKey::from_bytes(&who.0) else { return false };
        key.verify_strict(&self.message.serialize(), &Signature::from_bytes(&self.signatures[slot])).is_ok()
    }

    /// Whether every signer has signed.
    pub fn fully_signed(&self) -> bool {
        self.message.signers().iter().all(|s| self.signed_by(s))
    }

    /// The transaction's id on chain: its first signature, in base58.
    pub fn id(&self) -> String {
        bs58::encode(self.signatures[0]).into_string()
    }

    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(512);
        put_len(&mut out, self.signatures.len());
        for s in &self.signatures {
            out.extend_from_slice(s);
        }
        out.extend_from_slice(&self.message.serialize());
        out
    }

    /// Read a transaction, strictly: every byte accounted for, one signature place per signer.
    pub fn parse(bytes: &[u8]) -> Result<Transaction, String> {
        if bytes.len() > MAX_TRANSACTION_BYTES {
            return Err(format!("the transaction is {} bytes; at most {MAX_TRANSACTION_BYTES}", bytes.len()));
        }
        let mut r = Reader { data: bytes, at: 0 };
        let n = r.len()?;
        let signatures: Vec<[u8; 64]> = (0..n).map(|_| r.take(64).map(|s| s.try_into().expect("64 bytes"))).collect::<Result<_, _>>()?;
        let message = Message::read(&mut r)?;
        if r.at != bytes.len() {
            return Err("the transaction has bytes after its end".into());
        }
        if signatures.len() != usize::from(message.required_signatures) {
            return Err("the transaction's signature places don't match its signers".into());
        }
        Ok(Transaction { signatures, message })
    }

    pub fn to_base64(&self) -> String {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(self.serialize())
    }
    pub fn from_base64(text: &str) -> Result<Transaction, String> {
        use base64::Engine;
        // 1232 bytes are 1644 base64 characters.
        if text.len() > 1700 {
            return Err("the transaction is too large".into());
        }
        Transaction::parse(&base64::engine::general_purpose::STANDARD.decode(text).map_err(|_| "the transaction isn't base64")?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u8) -> SigningKey {
        SigningKey::from_bytes(&[n; 32])
    }
    fn who(n: u8) -> Address {
        Address::from_key(&key(n).verifying_key())
    }
    fn sample() -> (Message, Vec<Instruction>) {
        let program = Address([200; 32]);
        let ixs = vec![
            Instruction { program, accounts: vec![AccountMeta::writable_signer(who(2)), AccountMeta::writable(Address([50; 32])), AccountMeta::readonly(Address([60; 32])), AccountMeta::signer(who(3))], data: vec![1, 2, 3] },
            // The same account again with fewer privileges, and the fee payer as an account.
            Instruction { program: Address([201; 32]), accounts: vec![AccountMeta::readonly(who(2)), AccountMeta::readonly(who(1)), AccountMeta::writable(Address([60; 32]))], data: vec![] },
        ];
        (Message::compile(&who(1), &ixs, [7; 32]).unwrap(), ixs)
    }

    #[test]
    fn a_message_orders_accounts_by_privilege_with_the_fee_payer_first() {
        let (m, ixs) = sample();
        assert_eq!((m.required_signatures, m.readonly_signed, m.readonly_unsigned), (3, 1, 2));
        assert_eq!(m.keys.len(), 7, "each account once");
        assert_eq!(m.fee_payer(), &who(1));
        assert_eq!(m.signers(), &[who(1), who(2), who(3)], "fee payer, the writable signer, the read-only signer");
        assert_eq!((m.is_writable(0), m.is_writable(1), m.is_writable(2)), (true, true, false));
        // [50] and [60] are writable (60 because the second instruction asks), the two programs read-only.
        assert_eq!(&m.keys[3..5], &[Address([50; 32]), Address([60; 32])]);
        assert_eq!(&m.keys[5..7], &[Address([200; 32]), Address([201; 32])]);
        assert!(m.is_writable(3) && m.is_writable(4) && !m.is_writable(5) && !m.is_writable(6));
        // Resolved back, each instruction names the same program, accounts and data, with the
        // privileges widened to the union.
        for (i, ix) in ixs.iter().enumerate() {
            let back = m.instruction(i);
            assert_eq!((back.program, &back.data), (ix.program, &ix.data));
            assert_eq!(back.accounts.iter().map(|a| a.key).collect::<Vec<_>>(), ix.accounts.iter().map(|a| a.key).collect::<Vec<_>>());
            for (b, a) in back.accounts.iter().zip(&ix.accounts) {
                assert!(b.signer >= a.signer && b.writable >= a.writable, "never fewer privileges than asked");
            }
        }
        assert!(m.instruction(1).accounts[2].writable && m.instruction(0).accounts[2].writable, "[60] is writable in both: the union");
    }

    #[test]
    fn a_transaction_round_trips_and_its_bytes_are_the_wire_format() {
        let (m, _) = sample();
        let mut tx = Transaction::unsigned(m.clone());
        let bytes = m.serialize();
        // Version prefix, header, count, keys, blockhash, instructions, no lookups.
        assert_eq!(&bytes[..5], &[0x80, 3, 1, 2, 7]);
        assert_eq!(&bytes[5..37], &who(1).0);
        assert_eq!(&bytes[5 + 7 * 32..5 + 7 * 32 + 32], &[7u8; 32]);
        let ix_at = 5 + 7 * 32 + 32;
        assert_eq!(&bytes[ix_at..ix_at + 11], &[2, 5, 4, 1, 3, 4, 2, 3, 1, 2, 3], "two instructions; the first: program 5, four accounts, three data bytes");
        assert_eq!(bytes.last(), Some(&0), "no address tables");
        assert!(!tx.fully_signed());
        for k in [1u8, 2, 3] {
            tx.sign(&key(k)).unwrap();
        }
        assert!(tx.sign(&key(9)).is_err(), "not a signer of this transaction");
        assert!(tx.fully_signed() && tx.signed_by(&who(2)) && !tx.signed_by(&who(9)));
        let wire = tx.serialize();
        assert_eq!(wire[0], 3);
        assert_eq!(wire.len(), 1 + 3 * 64 + bytes.len());
        assert_eq!(Transaction::parse(&wire).unwrap(), tx);
        assert_eq!(Transaction::from_base64(&tx.to_base64()).unwrap(), tx);
        assert_eq!(tx.id(), bs58::encode(tx.signatures[0]).into_string());
        // A changed message no longer carries valid signatures.
        let mut changed = tx.clone();
        changed.message.recent_blockhash = [8; 32];
        assert!(!changed.signed_by(&who(1)));
    }

    #[test]
    fn a_malformed_transaction_is_refused() {
        let (m, _) = sample();
        let mut tx = Transaction::unsigned(m);
        tx.sign(&key(1)).unwrap();
        let wire = tx.serialize();
        // Cut short anywhere, or with a byte added: refused, never a panic.
        for cut in 0..wire.len() {
            assert!(Transaction::parse(&wire[..cut]).is_err(), "cut at {cut}");
        }
        let mut longer = wire.clone();
        longer.push(0);
        assert!(Transaction::parse(&longer).unwrap_err().contains("after its end"));
        // Fewer signature places than signers.
        let mut short = vec![2u8];
        short.extend_from_slice(&wire[1 + 64..]);
        assert!(Transaction::parse(&short).is_err());
        // An instruction pointing past the accounts.
        let msg_at = 1 + 3 * 64;
        let ix_at = msg_at + 5 + 7 * 32 + 32;
        let mut bad_index = wire.clone();
        bad_index[ix_at + 1] = 7;
        assert!(Transaction::parse(&bad_index).unwrap_err().contains("doesn't name"));
        // A header that claims more signers than accounts, or all signers read-only.
        let mut bad_header = wire.clone();
        bad_header[msg_at + 1] = 9;
        assert!(Transaction::parse(&bad_header).is_err());
        let mut no_writer = wire.clone();
        no_writer[msg_at + 2] = 3;
        assert!(Transaction::parse(&no_writer).is_err());
        // An account named twice.
        let mut twice = wire.clone();
        let keys_at = msg_at + 5;
        let (first, second) = (keys_at, keys_at + 32);
        let copy: Vec<u8> = twice[first..first + 32].to_vec();
        twice[second..second + 32].copy_from_slice(&copy);
        assert!(Transaction::parse(&twice).unwrap_err().contains("twice"));
        // A version this code doesn't read, and a length written with a wasted byte.
        let mut v1 = wire.clone();
        v1[msg_at] = 0x81;
        assert!(Transaction::parse(&v1).unwrap_err().contains("version 1"));
        let mut padded = vec![0x83, 0x00];
        padded.extend_from_slice(&wire[1..]);
        assert!(Transaction::parse(&padded).unwrap_err().contains("longer than it needs"));
        // Too large to be a transaction at all, and not base64.
        assert!(Transaction::parse(&vec![0u8; MAX_TRANSACTION_BYTES + 1]).is_err());
        assert!(Transaction::from_base64("not base64!").is_err());
        assert!(Transaction::from_base64(&"A".repeat(5_000)).is_err());
        // Address tables are read (so their count is known) even though none is ever accepted.
        let mut with_table = wire[..wire.len() - 1].to_vec();
        with_table.push(1);
        with_table.extend_from_slice(&[9u8; 32]);
        with_table.extend_from_slice(&[1, 0, 1, 1]);
        let tabled = Transaction::parse(&with_table).unwrap();
        assert_eq!(tabled.message.lookups, 1);
        assert!(!tabled.signed_by(&who(1)), "and a signature on such a message is never taken as valid");
    }

    #[test]
    fn compact_lengths_are_solanas() {
        for (n, bytes) in [(0usize, vec![0u8]), (5, vec![5]), (127, vec![0x7f]), (128, vec![0x80, 0x01]), (16_383, vec![0xff, 0x7f]), (16_384, vec![0x80, 0x80, 0x01]), (65_535, vec![0xff, 0xff, 0x03])] {
            let mut out = Vec::new();
            put_len(&mut out, n);
            assert_eq!(out, bytes, "{n}");
            assert_eq!(Reader { data: &bytes, at: 0 }.len().unwrap(), n);
        }
        for bad in [vec![0x80u8], vec![0x80, 0x80], vec![0x80, 0x80, 0x80, 0x01], vec![0xff, 0xff, 0x04], vec![0x80, 0x00], vec![0xff, 0x80, 0x00]] {
            assert!(Reader { data: &bad, at: 0 }.len().is_err(), "{bad:?}");
        }
    }
}
