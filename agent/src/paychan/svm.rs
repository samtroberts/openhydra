//! The Solana byte formats behind x402 `batch-settlement`: addresses, the channel's address, the
//! voucher a buyer signs, the two other signed messages, and the channel account as the chain
//! stores it.
//!
//! The money sits in the Solana Foundation's payment-channels program
//! (<https://github.com/solana-foundation/payment-channels>), which this code neither contains nor
//! changes. Everything here is arithmetic on bytes: nothing reads the network. Each format is
//! pinned by a test against a fixed value taken from the x402 reference implementation
//! (`go/mechanisms/svm/paymentchannels`), so a slip here fails a test, not a payment.
//!
//! Spec: `specs/schemes/batch-settlement/scheme_batch_settlement_svm.md` in
//! <https://github.com/x402-foundation/x402>.

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use sha2::{Digest, Sha256};

/// The payment-channels program (the same address on mainnet and devnet). It is a constant of the
/// scheme: a value offered by a peer is never used in its place.
pub const PROGRAM_ID: &str = "CHNLxYvVA28MJP9PrFuDXccuoGXAx7jBacfLEkahyGsX";
pub const TOKEN_PROGRAM: &str = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA";
pub const TOKEN_2022_PROGRAM: &str = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb";
pub const ASSOCIATED_TOKEN_PROGRAM: &str = "ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL";
/// CAIP-2 network ids.
pub const NETWORK_MAINNET: &str = "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp";
pub const NETWORK_DEVNET: &str = "solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1";
/// USDC's mint.
pub const USDC_MAINNET: &str = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v";
pub const USDC_DEVNET: &str = "4zMMC9srt5Ri5X14GAgXhaHii3GnPAEERYPJgZJDncDU";
/// The longest grace period (a buyer's wait to leave on its own) a provider may offer on mainnet
/// during the beta: 48 hours (G7).
pub const MAINNET_BETA_MAX_GRACE_SECS: u64 = 172_800;

/// The short name of a CAIP-2 network id, for messages and file names: "mainnet", "devnet", or
/// the id itself.
pub fn network_name(network: &str) -> &str {
    match network {
        NETWORK_MAINNET => "mainnet",
        NETWORK_DEVNET => "devnet",
        other => other,
    }
}

/// Which known network a genesis hash is (`getGenesisHash`): a CAIP-2 id is `solana:` and the
/// first 32 characters of its network's genesis hash.
pub fn network_of_genesis(genesis: &str) -> Option<&'static str> {
    [NETWORK_MAINNET, NETWORK_DEVNET].into_iter().find(|n| n.strip_prefix("solana:").is_some_and(|p| genesis.len() >= 32 && genesis.starts_with(p)))
}

/// The USDC mint of a known network.
pub fn usdc_of(network: &str) -> Option<&'static str> {
    match network {
        NETWORK_MAINNET => Some(USDC_MAINNET),
        NETWORK_DEVNET => Some(USDC_DEVNET),
        _ => None,
    }
}

/// How many slots after `open_slot` a channel's address stays reserved (the program's
/// `OPEN_SLOT_WINDOW`): an `open` must name a slot no older than this.
pub const OPEN_SLOT_WINDOW: u64 = 1_500;
/// A voucher is exactly this many bytes when signed.
pub const VOUCHER_MESSAGE_LEN: usize = 50;
const VOUCHER_MAGIC: [u8; 2] = [0x56, 0x01];
const AUTHORIZATION_DOMAIN: &[u8] = b"x402-batch-authorization-v2";
const CLOSE_DOMAIN: &[u8] = b"x402:batch-settlement:svm:close:v1";
const BINDING_MEMO_PREFIX: &str = "x402:batch-settlement:svm:rcvauth:v1:";
/// The whole of a payout, in the program's units (basis points).
pub const FULL_SHARE_BPS: u16 = 10_000;
/// The channel account's size on chain.
pub const CHANNEL_ACCOUNT_LEN: usize = 256;
/// An SPL token account's size on chain: the channel's escrow is one.
pub const TOKEN_ACCOUNT_LEN: usize = 165;
/// The accounts an open creates, by size: the channel and its escrow token account. Their rent is
/// paid by the seller's fee payer, and comes back to it when the channel closes (the escrow's at the
/// close, the channel's once it is reclaimed).
pub const OPEN_ACCOUNT_LENS: [usize; 2] = [CHANNEL_ACCOUNT_LEN, TOKEN_ACCOUNT_LEN];
/// The rent an open locks, in lamports, when the chain can't be asked: what devnet and mainnet both
/// charged on 23 Dec 2026 for [`OPEN_ACCOUNT_LENS`] (988,800 + 754,475; 2,575 a byte with the 128-byte
/// account overhead). The private test chain of 7 Dec charged the older rate (4,711,920), which is
/// why the figure is read from the chain where there is one ([`super::rpc::Rpc::open_rent`]).
pub const OPEN_RENT_FALLBACK_LAMPORTS: u64 = 1_743_275;
/// The first byte of a channel account; a closed channel's marker starts with the other value.
pub const ACCOUNT_CHANNEL: u8 = 1;
pub const ACCOUNT_CLOSED_CHANNEL: u8 = 2;

/// A Solana address: 32 bytes, written in base58.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Address(pub [u8; 32]);

impl Address {
    /// Read a base58 address. Anything that isn't exactly 32 bytes is refused.
    pub fn parse(text: &str) -> Result<Address, String> {
        // 32 bytes are 32 to 44 base58 characters; refusing the rest first bounds the work.
        if text.len() < 32 || text.len() > 44 {
            return Err(format!("'{}' isn't a Solana address", text.chars().take(60).collect::<String>()));
        }
        let mut out = [0u8; 32];
        match bs58::decode(text).onto(&mut out) {
            Ok(32) => Ok(Address(out)),
            _ => Err(format!("'{text}' isn't a Solana address")),
        }
    }
    pub fn from_key(key: &VerifyingKey) -> Address {
        Address(key.to_bytes())
    }
    /// Whether these bytes are a point on the Ed25519 curve (so, possibly someone's key). A
    /// program-derived address never is.
    pub fn is_on_curve(&self) -> bool {
        curve_point(&self.0)
    }
}

impl std::fmt::Display for Address {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&bs58::encode(self.0).into_string())
    }
}
impl std::fmt::Debug for Address {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Address({self})")
    }
}

/// Whether `bytes` decompress to a curve point (Solana's own test for "on curve").
fn curve_point(bytes: &[u8; 32]) -> bool {
    VerifyingKey::from_bytes(bytes).is_ok()
}

/// Solana's `find_program_address`: the address a program owns for `seeds`, and the "bump" byte
/// that put it off the curve. The first bump from 255 down whose hash is not a curve point wins.
pub fn find_program_address(seeds: &[&[u8]], program: &Address) -> Option<(Address, u8)> {
    if seeds.len() > 15 || seeds.iter().any(|s| s.len() > 32) {
        return None;
    }
    for bump in (0..=255u8).rev() {
        let mut h = Sha256::new();
        for s in seeds {
            h.update(s);
        }
        h.update([bump]);
        h.update(program.0);
        h.update(b"ProgramDerivedAddress");
        let candidate: [u8; 32] = h.finalize().into();
        if !curve_point(&candidate) {
            return Some((Address(candidate), bump));
        }
    }
    None
}

fn program_id() -> Address {
    Address::parse(PROGRAM_ID).expect("the program id is an address")
}

/// What fixes a channel's address: who pays in, who sponsors it, the token, who signs vouchers,
/// and two numbers that make it unique.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelSeeds {
    /// The buyer's wallet (`Channel.payer`).
    pub payer: Address,
    /// The sponsor (`Channel.payee` and `rent_payer`; x402's `extra.feePayer`).
    pub fee_payer: Address,
    /// The token's mint.
    pub mint: Address,
    /// Who signs vouchers (`Channel.authorized_signer`).
    pub payer_authorizer: Address,
    pub salt: u64,
    pub open_slot: u64,
}

/// The channel's address (x402's `channelId`): seeds `"channel"`, payer, fee payer, mint, voucher
/// signer, salt and open slot (both little-endian), under the payment-channels program.
pub fn channel_id(seeds: &ChannelSeeds) -> Address {
    let (salt, slot) = (seeds.salt.to_le_bytes(), seeds.open_slot.to_le_bytes());
    find_program_address(&[b"channel", &seeds.payer.0, &seeds.fee_payer.0, &seeds.mint.0, &seeds.payer_authorizer.0, &salt, &slot], &program_id())
        .expect("seven short seeds always derive")
        .0
}

/// The token account an owner holds for a mint, by the usual rule (the "associated" account).
pub fn associated_token_account(owner: &Address, mint: &Address, token_program: &Address) -> Address {
    let ata = Address::parse(ASSOCIATED_TOKEN_PROGRAM).expect("a constant address");
    find_program_address(&[&owner.0, &token_program.0, &mint.0], &ata).expect("three short seeds always derive").0
}

// ── the voucher ──

/// The 50 bytes a voucher's signature covers:
/// `0x56 0x01 || channelId || u64le(cumulativeAmount) || i64le(expiresAt)`.
pub fn voucher_message(channel: &Address, cumulative_amount: u64, expires_at: i64) -> [u8; VOUCHER_MESSAGE_LEN] {
    let mut out = [0u8; VOUCHER_MESSAGE_LEN];
    out[..2].copy_from_slice(&VOUCHER_MAGIC);
    out[2..34].copy_from_slice(&channel.0);
    out[34..42].copy_from_slice(&cumulative_amount.to_le_bytes());
    out[42..50].copy_from_slice(&expires_at.to_le_bytes());
    out
}

/// Sign a voucher: `key` says the channel may pay out up to `cumulative_amount` in all. Returns the
/// signature in base58, as it travels.
pub fn sign_voucher(key: &SigningKey, channel: &Address, cumulative_amount: u64, expires_at: i64) -> String {
    bs58::encode(key.sign(&voucher_message(channel, cumulative_amount, expires_at)).to_bytes()).into_string()
}

/// Whether `signature` (base58) is `signer`'s over that voucher.
pub fn verify_voucher(signature: &str, signer: &Address, channel: &Address, cumulative_amount: u64, expires_at: i64) -> bool {
    verify(signature, signer, &voucher_message(channel, cumulative_amount, expires_at))
}

/// Whether `signature` (base58, 64 bytes) is `signer`'s over `message`. Strict: a signature that
/// only a lenient verifier would pass is refused.
fn verify(signature: &str, signer: &Address, message: &[u8]) -> bool {
    // 64 bytes are at most 88 base58 characters.
    if signature.len() > 90 {
        return false;
    }
    let mut sig = [0u8; 64];
    if !matches!(bs58::decode(signature).onto(&mut sig), Ok(64)) {
        return false;
    }
    let Ok(key) = VerifyingKey::from_bytes(&signer.0) else { return false };
    key.verify_strict(message, &Signature::from_bytes(&sig)).is_ok() && key.verify(message, &Signature::from_bytes(&sig)).is_ok()
}

// ── the request authorization (server-signed vouchers) ──

/// What a buyer signs to let the operator charge one request up to `authorized_amount`, when the
/// operator signs the vouchers ("server mode"):
/// `"x402-batch-authorization-v2" || channelId || payer || operator || u16le(len) || requestId ||
/// u64le(authorizedAmount) || i64le(expiresAt)`.
pub fn authorization_message(channel: &Address, payer: &Address, operator: &Address, request_id: &str, authorized_amount: u64, expires_at: i64) -> Result<Vec<u8>, String> {
    let id = request_id.as_bytes();
    if id.is_empty() || id.len() > 256 {
        return Err("a request id must be 1 to 256 bytes".into());
    }
    let mut out = Vec::with_capacity(AUTHORIZATION_DOMAIN.len() + 114 + id.len());
    out.extend_from_slice(AUTHORIZATION_DOMAIN);
    out.extend_from_slice(&channel.0);
    out.extend_from_slice(&payer.0);
    out.extend_from_slice(&operator.0);
    out.extend_from_slice(&(id.len() as u16).to_le_bytes());
    out.extend_from_slice(id);
    out.extend_from_slice(&authorized_amount.to_le_bytes());
    out.extend_from_slice(&expires_at.to_le_bytes());
    Ok(out)
}

// ── the close authorization ──

/// What a seller's "receiver authorizer" key signs to let a channel be closed at a given voucher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloseBinding<'a> {
    /// The CAIP-2 network id.
    pub network: &'a str,
    pub fee_payer: Address,
    pub channel: Address,
    pub max_claimable_amount: u64,
    pub voucher_expires_at: i64,
    /// Unix seconds after which the authorization is no good.
    pub valid_before: i64,
}

/// The SHA-256 digest a close authorization signs:
/// `"x402:batch-settlement:svm:close:v1" || 0x00 || u16le(len(network)) || network || programId ||
/// feePayer || channelId || u64le(maxClaimableAmount) || i64le(voucherExpiresAt) || i64le(validBefore)`.
pub fn close_digest(b: &CloseBinding<'_>) -> Result<[u8; 32], String> {
    let network = b.network.as_bytes();
    if network.is_empty() || network.len() > 0xffff {
        return Err("the network id must be 1 to 65535 bytes".into());
    }
    if b.valid_before <= 0 {
        return Err("validBefore must be a positive time".into());
    }
    let mut h = Sha256::new();
    h.update(CLOSE_DOMAIN);
    h.update([0u8]);
    h.update((network.len() as u16).to_le_bytes());
    h.update(network);
    h.update(program_id().0);
    h.update(b.fee_payer.0);
    h.update(b.channel.0);
    h.update(b.max_claimable_amount.to_le_bytes());
    h.update(b.voucher_expires_at.to_le_bytes());
    h.update(b.valid_before.to_le_bytes());
    Ok(h.finalize().into())
}

pub fn sign_close(key: &SigningKey, b: &CloseBinding<'_>) -> Result<String, String> {
    Ok(bs58::encode(key.sign(&close_digest(b)?).to_bytes()).into_string())
}

/// Whether `signature` is `authorizer`'s over that close, and still in its window: `now` before
/// `valid_before`, and `valid_before` no further off than `max_timeout_secs`.
pub fn verify_close(signature: &str, authorizer: &Address, b: &CloseBinding<'_>, max_timeout_secs: i64, now: i64) -> bool {
    if !(now < b.valid_before && b.valid_before <= now.saturating_add(max_timeout_secs)) {
        return false;
    }
    close_digest(b).is_ok_and(|d| verify(signature, authorizer, &d))
}

/// The Memo text an `open` transaction carries to bind the channel to the seller's receiver
/// authorizer for its whole life.
pub fn binding_memo(receiver_authorizer: &Address) -> String {
    format!("{BINDING_MEMO_PREFIX}{receiver_authorizer}")
}

// ── the payout commitment ──

/// The hash the program keeps of who is paid from a channel: SHA-256 of the entries as the
/// program encodes them (a little-endian u32 count, then for each a 32-byte recipient and a
/// little-endian u16 share in basis points).
pub fn distribution_hash(entries: &[(Address, u16)]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update((entries.len() as u32).to_le_bytes());
    for (recipient, bps) in entries {
        h.update(recipient.0);
        h.update(bps.to_le_bytes());
    }
    h.finalize().into()
}

/// The only payout x402 `batch-settlement` allows: everything to the seller's `payTo`.
pub fn whole_to(pay_to: &Address) -> [u8; 32] {
    distribution_hash(&[(*pay_to, FULL_SHARE_BPS)])
}

// ── the channel account ──

/// Where a channel is in its life, as the program records it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelStatus {
    Open,
    /// Closed to new vouchers; the final payout and refund are due.
    Sealed,
    /// The buyer asked to close; the seller has the grace period to claim.
    Closing,
    /// Paid out and refunded; only the account's rent is left to reclaim.
    Distributed,
}

/// A channel account, decoded from the chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Channel {
    pub status: ChannelStatus,
    pub salt: u64,
    /// What the buyer has put in, in the token's smallest unit.
    pub deposit: u64,
    /// The highest voucher total claimed on chain so far.
    pub settled: u64,
    /// How much of `settled` has been paid out.
    pub payout_watermark: u64,
    /// When the buyer asked to close (Unix seconds), or 0.
    pub closure_started_at: i64,
    pub payer_withdrawn_at: i64,
    /// The forced-close grace period, in seconds.
    pub grace_period: u32,
    pub distribution_hash: [u8; 32],
    pub payer: Address,
    pub payee: Address,
    pub authorized_signer: Address,
    pub mint: Address,
    pub rent_payer: Address,
    pub open_slot: u64,
}

impl Channel {
    /// Decode a channel account's data. An account that isn't an open-format channel (too short,
    /// another kind of account, a status this code doesn't know) is refused.
    pub fn decode(data: &[u8]) -> Result<Channel, String> {
        if data.len() < CHANNEL_ACCOUNT_LEN {
            return Err(format!("a channel account is {CHANNEL_ACCOUNT_LEN} bytes; this one is {}", data.len()));
        }
        // The program's account discriminator (its IDL's `accountDiscriminator`): 1 is a channel,
        // 2 a closed-channel marker. (The generated Rust enum lists them without values; the chain
        // writes 1, as the test chain showed.)
        if data[0] != ACCOUNT_CHANNEL {
            return Err(format!("account kind {} is not a payment channel", data[0]));
        }
        let status = match data[3] {
            0 => ChannelStatus::Open,
            1 => ChannelStatus::Sealed,
            2 => ChannelStatus::Closing,
            3 => ChannelStatus::Distributed,
            other => return Err(format!("unknown channel status {other}")),
        };
        let u64_at = |at: usize| u64::from_le_bytes(data[at..at + 8].try_into().expect("8 bytes"));
        let i64_at = |at: usize| i64::from_le_bytes(data[at..at + 8].try_into().expect("8 bytes"));
        let key_at = |at: usize| Address(data[at..at + 32].try_into().expect("32 bytes"));
        Ok(Channel {
            status,
            salt: u64_at(4),
            deposit: u64_at(12),
            settled: u64_at(20),
            payout_watermark: u64_at(28),
            closure_started_at: i64_at(36),
            payer_withdrawn_at: i64_at(44),
            grace_period: u32::from_le_bytes(data[52..56].try_into().expect("4 bytes")),
            distribution_hash: data[56..88].try_into().expect("32 bytes"),
            payer: key_at(88),
            payee: key_at(120),
            authorized_signer: key_at(152),
            mint: key_at(184),
            rent_payer: key_at(216),
            open_slot: u64_at(248),
        })
    }

    /// The seeds this account's own fields give: its address must be [`channel_id`] of them.
    pub fn seeds(&self) -> ChannelSeeds {
        ChannelSeeds { payer: self.payer, fee_payer: self.payee, mint: self.mint, payer_authorizer: self.authorized_signer, salt: self.salt, open_slot: self.open_slot }
    }

    /// The account's bytes as the chain would hold them ([`Self::decode`] read back): for test nodes.
    #[cfg(test)]
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut data = vec![0u8; CHANNEL_ACCOUNT_LEN];
        data[0] = ACCOUNT_CHANNEL;
        data[3] = match self.status {
            ChannelStatus::Open => 0,
            ChannelStatus::Sealed => 1,
            ChannelStatus::Closing => 2,
            ChannelStatus::Distributed => 3,
        };
        data[4..12].copy_from_slice(&self.salt.to_le_bytes());
        data[12..20].copy_from_slice(&self.deposit.to_le_bytes());
        data[20..28].copy_from_slice(&self.settled.to_le_bytes());
        data[28..36].copy_from_slice(&self.payout_watermark.to_le_bytes());
        data[36..44].copy_from_slice(&self.closure_started_at.to_le_bytes());
        data[44..52].copy_from_slice(&self.payer_withdrawn_at.to_le_bytes());
        data[52..56].copy_from_slice(&self.grace_period.to_le_bytes());
        data[56..88].copy_from_slice(&self.distribution_hash);
        for (at, key) in [(88, self.payer), (120, self.payee), (152, self.authorized_signer), (184, self.mint), (216, self.rent_payer)] {
            data[at..at + 32].copy_from_slice(&key.0);
        }
        data[248..256].copy_from_slice(&self.open_slot.to_le_bytes());
        data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u8) -> SigningKey {
        SigningKey::from_bytes(&[n; 32])
    }
    fn addr(text: &str) -> Address {
        Address::parse(text).unwrap()
    }

    #[test]
    fn addresses_are_32_bytes_of_base58_and_nothing_else() {
        let usdc = addr(USDC_MAINNET);
        assert_eq!(usdc.to_string(), USDC_MAINNET, "back to the same text");
        assert_eq!(hex::encode(usdc.0), "c6fa7af3bedbad3a3d65f36aabc97431b1bbe4c2d2f6e0e47ca60203452f5d61", "the bytes the reference's golden voucher carries");
        assert_eq!(addr("11111111111111111111111111111111").0, [0u8; 32], "the system program is 32 zero bytes");
        for bad in ["", "short", "0OIl0OIl0OIl0OIl0OIl0OIl0OIl0OIl0OIl", "1111111111111111111111111111111", &"1".repeat(33), &"z".repeat(44), &"1".repeat(500), "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1 "] {
            assert!(Address::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_voucher_bytes_match_the_cross_language_golden() {
        // go/mechanisms/svm/paymentchannels/voucher_test.go, TestVoucherMessageMatchesTheCrossLanguageGolden:
        // "The Rust program and the TypeScript SDK sign these exact bytes".
        let message = voucher_message(&addr(USDC_MAINNET), 1_000_000, 4_102_444_800);
        assert_eq!(hex::encode(message), "5601c6fa7af3bedbad3a3d65f36aabc97431b1bbe4c2d2f6e0e47ca60203452f5d6140420f0000000000005786f400000000");
        // The layout, field by field (TestVoucherMessageLayout).
        let channel = Address::from_key(&key(9).verifying_key());
        let m = voucher_message(&channel, 1858, 1_893_456_000);
        assert_eq!((&m[0..2], &m[2..34]), (&[0x56u8, 0x01][..], &channel.0[..]));
        assert_eq!((&m[34..42], &m[42..50]), (&1858u64.to_le_bytes()[..], &1_893_456_000i64.to_le_bytes()[..]));
    }

    #[test]
    fn a_voucher_verifies_only_as_signed() {
        let (signer, channel) = (key(1), Address::from_key(&key(2).verifying_key()));
        let who = Address::from_key(&signer.verifying_key());
        let sig = sign_voucher(&signer, &channel, 5_000, 0);
        assert!(verify_voucher(&sig, &who, &channel, 5_000, 0));
        // Any other amount, expiry, channel or signer: no.
        assert!(!verify_voucher(&sig, &who, &channel, 5_001, 0));
        assert!(!verify_voucher(&sig, &who, &channel, 5_000, 1));
        assert!(!verify_voucher(&sig, &who, &who, 5_000, 0));
        assert!(!verify_voucher(&sig, &Address::from_key(&key(3).verifying_key()), &channel, 5_000, 0));
        // Malformed signatures are refused, not a panic (the reference's cases).
        let zeros = bs58::encode([0u8; 64]).into_string();
        for bad in ["not-a-signature!!", &who.to_string(), &zeros, "", &"1".repeat(5_000)] {
            assert!(!verify_voucher(bad, &who, &channel, 5_000, 0), "{bad:?}");
        }
        // The program checks the same bytes with Ed25519 as everyone else does: a plain verify agrees.
        let raw: [u8; 64] = bs58::decode(&sig).into_vec().unwrap().try_into().unwrap();
        assert!(signer.verifying_key().verify(&voucher_message(&channel, 5_000, 0), &Signature::from_bytes(&raw)).is_ok());
    }

    #[test]
    fn program_addresses_match_what_the_chain_derives() {
        // Real accounts: owners and their USDC token accounts as they stand on mainnet (read from
        // transactions on 7 Dec 2026). The chain derived each address by this same rule, with bump
        // bytes 255, 254 and 252: the last two prove the "skip a candidate that is a curve point"
        // step, which a wrong curve test would get wrong.
        let (token, usdc) = (addr(TOKEN_PROGRAM), addr(USDC_MAINNET));
        let ata = addr(ASSOCIATED_TOKEN_PROGRAM);
        for (owner, account, bump) in MAINNET_USDC_ACCOUNTS {
            let owner = addr(owner);
            assert_eq!(associated_token_account(&owner, &usdc, &token).to_string(), *account);
            assert_eq!(find_program_address(&[&owner.0, &token.0, &usdc.0], &ata).unwrap().1, *bump);
        }
        // The same answers as an independent calculation (plain Python, its own curve arithmetic)
        // for a channel and for the program's event authority, bumps 253 and 249.
        let seeds = ChannelSeeds { payer: Address([1; 32]), fee_payer: Address([2; 32]), mint: usdc, payer_authorizer: Address([3; 32]), salt: 42, open_slot: 341_000_000 };
        assert_eq!(channel_id(&seeds).to_string(), "95qQwzuMDHVcs3JFxSWNibDuUsEMiirzZeSrgXdCPkvf");
        assert_eq!(find_program_address(&[b"event_authority"], &program_id()).unwrap(), (addr("75c2huVzDW1Eq4kD86by5392sjdJzuAT195XNgP2f2tX"), 249));
        // A derived address is never a curve point, and the bump is the first that makes it so.
        let program = program_id();
        let (pda, bump) = find_program_address(&[b"event_authority"], &program).unwrap();
        assert!(!pda.is_on_curve());
        for higher in (bump as u16 + 1)..=255 {
            let mut h = Sha256::new();
            h.update(b"event_authority");
            h.update([higher as u8]);
            h.update(program.0);
            h.update(b"ProgramDerivedAddress");
            let candidate: [u8; 32] = h.finalize().into();
            assert!(curve_point(&candidate), "bump {higher} was skipped only because it is on the curve");
        }
        assert!(Address::from_key(&key(1).verifying_key()).is_on_curve(), "a real key is on the curve");
        assert!(find_program_address(&[&[0u8; 33]], &program).is_none(), "a seed over 32 bytes is refused");
    }
    /// (owner, its USDC associated token account, the bump the chain used).
    const MAINNET_USDC_ACCOUNTS: &[(&str, &str, u8)] = &[
        ("yBPHKErSpqFPzzjci2ASLDS9Bi8vHNmthJ6Jtjf6Tqe", "2vRxh6LKTUwYsey2w8gpFXWdyappiica4i21CpxmMgQr", 255),
        ("3vDYgvu8V1SDjkppDNVZr2JZAioZ3LGMyqHJ6TzJ9pYb", "7P8CLaHZu6ZugJ7AEBSVzucNcEVTM1NBLi1UNe3yYxb4", 254),
        ("J95uU8JeFEGi9A5y3mHRNTM5nNkYSVM2RZ7twqJuYMyw", "2jL42BUVEq6YnXWYXqXMvdUHWccD1EtKzqz8cDM4xfDX", 254),
        ("4K3a2ucXiGvuMJMPNneRDyzmNp6i4RdzXJmBdWwGwPEh", "BAXACVN3RqZvGjfPxdR5er2o2LEJsSo1LVuYq6KCeQ64", 252),
    ];

    #[test]
    fn a_channel_id_changes_with_every_seed() {
        let k = |n| Address::from_key(&key(n).verifying_key());
        let base = ChannelSeeds { payer: k(1), fee_payer: k(2), mint: addr(USDC_DEVNET), payer_authorizer: k(3), salt: 42, open_slot: 341_000_000 };
        let id = channel_id(&base);
        assert!(!id.is_on_curve());
        assert_eq!(id, channel_id(&base), "the same seeds, the same address");
        let variants = [
            ChannelSeeds { payer: k(9), ..base },
            ChannelSeeds { fee_payer: k(9), ..base },
            ChannelSeeds { mint: addr(USDC_MAINNET), ..base },
            ChannelSeeds { payer_authorizer: k(9), ..base },
            ChannelSeeds { salt: 43, ..base },
            ChannelSeeds { open_slot: 341_000_001, ..base },
            // Swapping two roles is a different channel too.
            ChannelSeeds { payer: base.fee_payer, fee_payer: base.payer, ..base },
        ];
        for v in variants {
            assert_ne!(channel_id(&v), id, "{v:?}");
        }
    }

    #[test]
    fn the_payout_commitment_matches_the_reference_golden() {
        // go/mechanisms/svm/paymentchannels/generated_wire_test.go,
        // TestGeneratedDistributionAndVoucherMatchGoldens: two recipients, 75% and 25%.
        let hash = distribution_hash(&[(Address([1; 32]), 7_500), (Address([2; 32]), 2_500)]);
        assert_eq!(hex::encode(hash), "54c8975587750e8821e93f5d4af607d20d55a58ba1b9a4b49f72a542ed874a3f");
        // The one x402 allows: all of it to payTo. Another receiver, or a share short of all, differs.
        let pay_to = Address([7; 32]);
        assert_eq!(whole_to(&pay_to), distribution_hash(&[(pay_to, 10_000)]));
        assert_ne!(whole_to(&pay_to), whole_to(&Address([8; 32])));
        assert_ne!(whole_to(&pay_to), distribution_hash(&[(pay_to, 9_999)]));
    }

    #[test]
    fn the_request_authorization_bytes_are_laid_out_as_the_spec_says() {
        let (channel, payer, operator) = (Address([1; 32]), Address([2; 32]), Address([3; 32]));
        let m = authorization_message(&channel, &payer, &operator, "req-1", 1_000, 1_758_215_100).unwrap();
        assert_eq!(m.len(), 27 + 114 + 5, "the reference sizes it as domain + 114 + the id");
        assert_eq!(&m[..27], b"x402-batch-authorization-v2");
        assert_eq!((&m[27..59], &m[59..91], &m[91..123]), (&[1u8; 32][..], &[2u8; 32][..], &[3u8; 32][..]));
        assert_eq!((&m[123..125], &m[125..130]), (&5u16.to_le_bytes()[..], &b"req-1"[..]));
        assert_eq!((&m[130..138], &m[138..146]), (&1_000u64.to_le_bytes()[..], &1_758_215_100i64.to_le_bytes()[..]));
        assert!(authorization_message(&channel, &payer, &operator, "", 1, 1).is_err());
        assert!(authorization_message(&channel, &payer, &operator, &"x".repeat(257), 1, 1).is_err());
        assert!(authorization_message(&channel, &payer, &operator, &"x".repeat(256), 1, 1).is_ok());
    }

    #[test]
    fn a_close_authorization_binds_every_field_and_its_window() {
        const NOW: i64 = 1_800_000_000;
        let authorizer = key(5);
        let who = Address::from_key(&authorizer.verifying_key());
        let base = CloseBinding { network: NETWORK_DEVNET, fee_payer: Address([2; 32]), channel: Address([1; 32]), max_claimable_amount: 5_000, voucher_expires_at: 0, valid_before: NOW + 120 };
        // The digest is the SHA-256 of exactly the spec's bytes.
        let mut expected = Vec::new();
        expected.extend_from_slice(b"x402:batch-settlement:svm:close:v1");
        expected.push(0);
        expected.extend_from_slice(&(NETWORK_DEVNET.len() as u16).to_le_bytes());
        expected.extend_from_slice(NETWORK_DEVNET.as_bytes());
        expected.extend_from_slice(&addr(PROGRAM_ID).0);
        expected.extend_from_slice(&[2u8; 32]);
        expected.extend_from_slice(&[1u8; 32]);
        expected.extend_from_slice(&5_000u64.to_le_bytes());
        expected.extend_from_slice(&0i64.to_le_bytes());
        expected.extend_from_slice(&(NOW + 120).to_le_bytes());
        assert_eq!(expected.len(), 34 + 1 + 2 + NETWORK_DEVNET.len() + 96 + 24, "the reference's length");
        assert_eq!(close_digest(&base).unwrap(), <[u8; 32]>::from(Sha256::digest(&expected)));
        // Every field changes it (the reference's variants).
        let variants = [
            CloseBinding { channel: Address([9; 32]), ..base.clone() },
            CloseBinding { fee_payer: Address([9; 32]), ..base.clone() },
            CloseBinding { max_claimable_amount: 5_001, ..base.clone() },
            CloseBinding { voucher_expires_at: 1, ..base.clone() },
            CloseBinding { valid_before: NOW + 121, ..base.clone() },
            CloseBinding { network: "solana:other", ..base.clone() },
        ];
        for v in &variants {
            assert_ne!(close_digest(v).unwrap(), close_digest(&base).unwrap(), "{v:?}");
        }
        assert!(close_digest(&CloseBinding { valid_before: 0, ..base.clone() }).is_err());
        assert!(close_digest(&CloseBinding { network: "", ..base.clone() }).is_err());
        // Signed and verified inside its window only, by its own key only.
        let sig = sign_close(&authorizer, &base).unwrap();
        assert!(verify_close(&sig, &who, &base, 300, NOW));
        assert!(!verify_close(&sig, &Address::from_key(&key(6).verifying_key()), &base, 300, NOW));
        assert!(!verify_close(&sig, &who, &CloseBinding { max_claimable_amount: 4_999, ..base.clone() }, 300, NOW));
        assert!(!verify_close(&sig, &who, &base, 300, NOW + 120), "at validBefore it has expired");
        assert!(!verify_close(&sig, &who, &base, 60, NOW), "further off than the timeout allows");
        assert!(!verify_close("nope", &who, &base, 300, NOW));
    }

    #[test]
    fn the_binding_memo_is_the_spec_text() {
        let a = Address::from_key(&key(4).verifying_key());
        assert_eq!(binding_memo(&a), format!("x402:batch-settlement:svm:rcvauth:v1:{a}"));
    }

    #[test]
    fn a_channel_account_decodes_by_the_program_layout() {
        // The offsets the reference pins in TestGeneratedChannelLayoutMatchesDecoder.
        let k = |n| Address::from_key(&key(n).verifying_key());
        let mut data = vec![0u8; CHANNEL_ACCOUNT_LEN];
        data[0] = 1; // a channel (the discriminator the program writes; pinned on a test chain)
        data[3] = 1; // Sealed
        data[4..12].copy_from_slice(&11u64.to_le_bytes());
        data[12..20].copy_from_slice(&10_000u64.to_le_bytes());
        data[20..28].copy_from_slice(&1_858u64.to_le_bytes());
        data[28..36].copy_from_slice(&1_000u64.to_le_bytes());
        data[36..44].copy_from_slice(&77i64.to_le_bytes());
        data[52..56].copy_from_slice(&3_600u32.to_le_bytes());
        data[56..88].copy_from_slice(&whole_to(&k(6)));
        data[88..120].copy_from_slice(&k(1).0);
        data[120..152].copy_from_slice(&k(2).0);
        data[152..184].copy_from_slice(&k(3).0);
        data[184..216].copy_from_slice(&k(4).0);
        data[216..248].copy_from_slice(&k(5).0);
        data[248..256].copy_from_slice(&341_000_000u64.to_le_bytes());
        let c = Channel::decode(&data).unwrap();
        assert_eq!((c.status, c.salt, c.deposit, c.settled, c.payout_watermark), (ChannelStatus::Sealed, 11, 10_000, 1_858, 1_000));
        assert_eq!((c.closure_started_at, c.grace_period, c.open_slot), (77, 3_600, 341_000_000));
        assert_eq!((c.payer, c.payee, c.authorized_signer, c.mint, c.rent_payer), (k(1), k(2), k(3), k(4), k(5)));
        assert_eq!(c.distribution_hash, whole_to(&k(6)));
        assert_eq!(c.seeds(), ChannelSeeds { payer: k(1), fee_payer: k(2), mint: k(4), payer_authorizer: k(3), salt: 11, open_slot: 341_000_000 });
        // Not a channel: too short, a closed-channel marker, an unknown status.
        assert!(Channel::decode(&data[..255]).is_err());
        for kind in [0u8, ACCOUNT_CLOSED_CHANNEL] {
            let mut closed = data.clone();
            closed[0] = kind;
            assert!(Channel::decode(&closed).unwrap_err().contains("not a payment channel"), "{kind}");
        }
        let mut odd = data;
        odd[3] = 4;
        assert!(Channel::decode(&odd).is_err());
    }

    /// G1: a CAIP-2 id names its network's genesis hash by its first 32 characters (both read by
    /// RPC on 23 Dec 2026); anything else is no known network.
    #[test]
    fn a_genesis_hash_names_its_network() {
        assert_eq!(network_of_genesis("5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d"), Some(NETWORK_MAINNET));
        assert_eq!(network_of_genesis("EtWTRABZaYq6iMfeYKouRu166VU2xqa1wcaWoxPkrZBG"), Some(NETWORK_DEVNET));
        for other in ["", "5eykt4Us", "F9K7UijTq9b8Gq3FDZPVpBBUnN2oN4GWuXNZhuUoK3Wg", "4uhcVJyU9pJkvQyS88uRDiswHXSCkY3zQawwpjk2NsNY"] {
            assert_eq!(network_of_genesis(other), None, "{other}");
        }
        assert_eq!((network_name(NETWORK_MAINNET), network_name(NETWORK_DEVNET), network_name("solana:x")), ("mainnet", "devnet", "solana:x"));
        assert_eq!((usdc_of(NETWORK_MAINNET), usdc_of(NETWORK_DEVNET), usdc_of("x")), (Some(USDC_MAINNET), Some(USDC_DEVNET), None));
    }

    #[test]
    fn a_channel_account_encodes_as_it_decodes() {
        let k = |n: u8| Address([n; 32]);
        let c = Channel { status: ChannelStatus::Closing, salt: 9, deposit: 5, settled: 4, payout_watermark: 3, closure_started_at: 2, payer_withdrawn_at: 1, grace_period: 900, distribution_hash: [7; 32], payer: k(1), payee: k(2), authorized_signer: k(3), mint: k(4), rent_payer: k(5), open_slot: 77 };
        assert_eq!(Channel::decode(&c.encode()).unwrap(), c);
    }
}
