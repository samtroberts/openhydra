//! The payment-channels program's instructions, the transactions built from them, and the check a
//! seller runs on a buyer's "open" or "top up" transaction before putting its own signature on it.
//!
//! The seller sponsors those transactions: it pays the network fee and, for an open, the rent of
//! the new accounts. So before it signs it reads the whole transaction and refuses anything but
//! the one canonical form (the specification's "client-supplied transaction acceptance policy",
//! Phase 1): its signature must authorise that spend and nothing else.
//!
//! Instruction layouts are the program's own (its IDL, `program/payment_channels/idl`).

use super::svm::{self, Address, ChannelSeeds, PROGRAM_ID};
use super::tx::{AccountMeta, Instruction, Message, Transaction, Version};
use super::wire::{code, Config, Refusal, Terms};

pub const SYSTEM_PROGRAM: &str = "11111111111111111111111111111111";
pub const RENT_SYSVAR: &str = "SysvarRent111111111111111111111111111111111";
pub const INSTRUCTIONS_SYSVAR: &str = "Sysvar1nstructions1111111111111111111111111";
pub const ED25519_PROGRAM: &str = "Ed25519SigVerify111111111111111111111111111";
pub const COMPUTE_BUDGET_PROGRAM: &str = "ComputeBudget111111111111111111111111111111";
pub const MEMO_PROGRAM: &str = "MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr";
/// The owner of the account stray tokens are swept to, fixed in the deployed program.
pub const TREASURY_OWNER_MAINNET: &str = "Cs2zdfUNonRdRGsiZUQQLdTxzxVvJZmgiX2mpLYKuEqP";
pub const TREASURY_OWNER_DEVNET: &str = "4zTeC5mVqWLruDexgU2mV66p9t5vCA9JyiZqdGDUspap";

/// The most a sponsored transaction may ask for (the specification's absolute maxima). This
/// seller takes far less: [`SPONSORED_MAX_COMPUTE_UNITS`] and [`PRIORITY_FEE_CEILING_MICRO_LAMPORTS`].
pub const MAX_COMPUTE_UNITS: u32 = 400_000;
pub const MAX_MICRO_LAMPORTS_PER_UNIT: u64 = 5_000_000;
/// What this code's own buyer asks for its open and top-up: the seller's sponsored cap. An open uses
/// 70,136 units plus 1,500 for each failed address-derivation try (the channel's, twice its
/// escrow's, the payer's token account's; rig run 5, 24 Dec), and each try fails about half the
/// time, so no fixed limit below the maximum always fits: at 120,000 about one open in 52,000 ran
/// out, at 200,000 about one in 5 × 10¹². No price is set, so the limit costs the seller nothing
/// (it pays the two signatures); one that still runs out is asked again with a new salt
/// ([`crate::consumer::ConsumerNode::open_channel`]).
pub const OPEN_COMPUTE_UNITS: u32 = SPONSORED_MAX_COMPUTE_UNITS;
/// The most compute a buyer-written open or top-up may ask of the seller who pays for it (B5): the
/// x402 reference buyer's default (200,000). Opens measured 69,762–106,136 units on the rig (24 Dec)
/// and top-ups 18,042–25,542; this code's own buyer asks this much ([`OPEN_COMPUTE_UNITS`]).
pub const SPONSORED_MAX_COMPUTE_UNITS: u32 = 200_000;
/// L7 (fix round 3): the most compute a transaction this code builds and pays for itself may use
/// (a seller's claim, seal, pay-out or reclaim; a buyer's leave and its finish). Measured on the rig
/// (24 Dec): the largest a seller sends is 58,591 units (a cooperative close: seal, pay-out and
/// refund), a buyer's finish 48,539; this is about twice that. Its dry run asks this much, its
/// limit is never set above it, and one that would need more isn't sent.
pub const OWN_MAX_COMPUTE_UNITS: u32 = 120_000;
/// The ceiling on the priority fee, in micro-lamports a compute unit: the most a seller pays on a
/// buyer-written transaction (B5), and the most this code offers on its own (G2,
/// [`super::rpc::Rpc::submit`]). 100,000 µlamports (0.1 lamport) a unit: at most 20,000 lamports
/// (0.00002 SOL) on a sponsored transaction at [`SPONSORED_MAX_COMPUTE_UNITS`], against 2,000,000
/// at the specification's maxima. A provider sets its own with `--channel-max-priority-fee`.
pub const PRIORITY_FEE_CEILING_MICRO_LAMPORTS: u64 = 100_000;

/// What a seller lets a buyer-written transaction it pays for ask (B5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sponsoring {
    /// The most compute units a `SetComputeUnitLimit` may ask.
    pub max_compute_units: u32,
    /// The most micro-lamports a compute unit a `SetComputeUnitPrice` may offer.
    pub max_micro_lamports: u64,
}

impl Default for Sponsoring {
    fn default() -> Sponsoring {
        Sponsoring { max_compute_units: SPONSORED_MAX_COMPUTE_UNITS, max_micro_lamports: PRIORITY_FEE_CEILING_MICRO_LAMPORTS }
    }
}

const IX_OPEN: u8 = 1;
const IX_SETTLE: u8 = 2;
const IX_TOP_UP: u8 = 3;
const IX_SETTLE_AND_SEAL: u8 = 4;
const IX_REQUEST_CLOSE: u8 = 5;
const IX_SEAL: u8 = 6;
const IX_DISTRIBUTE: u8 = 7;
const IX_WITHDRAW_PAYER: u8 = 8;
const IX_RECLAIM: u8 = 9;

fn a(text: &str) -> Address {
    Address::parse(text).expect("a constant address")
}
fn program() -> Address {
    a(PROGRAM_ID)
}
/// The program's event authority (seed `"event_authority"`).
pub fn event_authority() -> Address {
    svm::find_program_address(&[b"event_authority"], &program()).expect("one short seed always derives").0
}

fn entries(out: &mut Vec<u8>, recipients: &[(Address, u16)]) {
    out.extend_from_slice(&(recipients.len() as u32).to_le_bytes());
    for (recipient, bps) in recipients {
        out.extend_from_slice(&recipient.0);
        out.extend_from_slice(&bps.to_le_bytes());
    }
}

// ── instructions ──

/// `open`: create the channel for `seeds`, move `deposit` of the buyer's tokens into it, and fix
/// that everything it pays out goes to `pay_to`.
pub fn open(seeds: &ChannelSeeds, pay_to: &Address, deposit: u64, grace_period: u32, token_program: &Address) -> Instruction {
    let channel = svm::channel_id(seeds);
    let mut data = vec![IX_OPEN];
    data.extend_from_slice(&seeds.salt.to_le_bytes());
    data.extend_from_slice(&deposit.to_le_bytes());
    data.extend_from_slice(&grace_period.to_le_bytes());
    data.extend_from_slice(&seeds.open_slot.to_le_bytes());
    entries(&mut data, &[(*pay_to, svm::FULL_SHARE_BPS)]);
    Instruction {
        program: program(),
        accounts: vec![
            AccountMeta::writable_signer(seeds.payer),
            AccountMeta::writable_signer(seeds.fee_payer), // rent payer
            AccountMeta::readonly(seeds.fee_payer),        // payee
            AccountMeta::readonly(seeds.mint),
            AccountMeta::readonly(seeds.payer_authorizer),
            AccountMeta::writable(channel),
            AccountMeta::writable(svm::associated_token_account(&seeds.payer, &seeds.mint, token_program)),
            AccountMeta::writable(svm::associated_token_account(&channel, &seeds.mint, token_program)),
            AccountMeta::readonly(*token_program),
            AccountMeta::readonly(a(SYSTEM_PROGRAM)),
            AccountMeta::readonly(a(RENT_SYSVAR)),
            AccountMeta::readonly(a(svm::ASSOCIATED_TOKEN_PROGRAM)),
            AccountMeta::readonly(event_authority()),
            AccountMeta::readonly(program()),
        ],
        data,
    }
}

/// `top_up`: add `amount` of the buyer's tokens to its channel.
pub fn top_up(seeds: &ChannelSeeds, amount: u64, token_program: &Address) -> Instruction {
    let channel = svm::channel_id(seeds);
    let mut data = vec![IX_TOP_UP];
    data.extend_from_slice(&amount.to_le_bytes());
    Instruction {
        program: program(),
        accounts: vec![
            AccountMeta::writable_signer(seeds.payer),
            AccountMeta::writable(channel),
            AccountMeta::writable(svm::associated_token_account(&seeds.payer, &seeds.mint, token_program)),
            AccountMeta::writable(svm::associated_token_account(&channel, &seeds.mint, token_program)),
            AccountMeta::readonly(seeds.mint),
            AccountMeta::readonly(*token_program),
        ],
        data,
    }
}

/// The Ed25519 check the chain itself runs on a voucher: the program reads it from the
/// instruction just before its own. One signature; key at 16, signature at 48, message at 112.
pub fn ed25519_verify(signer: &Address, signature: &[u8; 64], message: &[u8]) -> Instruction {
    const HERE: u16 = u16::MAX; // "in this instruction"
    let mut data = Vec::with_capacity(112 + message.len());
    data.extend_from_slice(&[1, 0]);
    for v in [48u16, HERE, 16, HERE, 112, message.len() as u16, HERE] {
        data.extend_from_slice(&v.to_le_bytes());
    }
    data.extend_from_slice(&signer.0);
    data.extend_from_slice(signature);
    data.extend_from_slice(message);
    Instruction { program: a(ED25519_PROGRAM), accounts: vec![], data }
}

fn signature_bytes(signature: &str) -> Result<[u8; 64], String> {
    let mut out = [0u8; 64];
    match bs58::decode(signature).onto(&mut out) {
        Ok(64) => Ok(out),
        _ => Err("the voucher's signature isn't 64 bytes of base58".into()),
    }
}

/// Claim a voucher: the chain checks its signature, then `settle` raises what the channel has
/// settled to the voucher's total. Anyone may send it; the buyer's signature is the authority.
pub fn settle(channel: &Address, voucher_signer: &Address, max_claimable: u64, signature: &str) -> Result<Vec<Instruction>, String> {
    let message = svm::voucher_message(channel, max_claimable, 0);
    Ok(vec![
        ed25519_verify(voucher_signer, &signature_bytes(signature)?, &message),
        Instruction { program: program(), accounts: vec![AccountMeta::writable(*channel), AccountMeta::readonly(a(INSTRUCTIONS_SYSVAR))], data: vec![IX_SETTLE] },
    ])
}

/// Close a channel from the sponsor's seat (`payee`), optionally claiming a last voucher first.
pub fn settle_and_seal(payee: &Address, channel: &Address, voucher: Option<(&Address, u64, &str)>) -> Result<Vec<Instruction>, String> {
    let mut out = Vec::new();
    if let Some((signer, max_claimable, signature)) = voucher {
        out.push(ed25519_verify(signer, &signature_bytes(signature)?, &svm::voucher_message(channel, max_claimable, 0)));
    }
    out.push(Instruction {
        program: program(),
        accounts: vec![AccountMeta::signer(*payee), AccountMeta::writable(*channel), AccountMeta::readonly(a(INSTRUCTIONS_SYSVAR))],
        data: vec![IX_SETTLE_AND_SEAL, u8::from(voucher.is_some())],
    });
    Ok(out)
}

/// The buyer asks to close: the seller then has the grace period to claim.
pub fn request_close(payer: &Address, channel: &Address) -> Instruction {
    Instruction { program: program(), accounts: vec![AccountMeta::signer(*payer), AccountMeta::writable(*channel)], data: vec![IX_REQUEST_CLOSE] }
}

/// Seal a channel whose grace period has run out. Anyone may send it.
pub fn seal(channel: &Address) -> Instruction {
    Instruction { program: program(), accounts: vec![AccountMeta::writable(*channel)], data: vec![IX_SEAL] }
}

/// Pay out what has been settled to `pay_to`; on a sealed channel, also return the rest to the
/// buyer and close the escrow. Anyone may send it.
///
/// Found on a test chain: the program's treasury must already have a token account for the mint
/// (`ATA(treasury_owner, mint)`), even when nothing is swept to it; without one every
/// `distribute` is refused with error 2402 (`invalidTreasuryTokenAccount`, 0x962), a pay-out from
/// an open channel as much as a close. [`create_token_account`] makes it (once per mint, by
/// anyone, and its rent is never returned). The payee's (sponsor key's) token account, which gets
/// nothing in this scheme, need not exist. On a sealed channel opened less
/// than [`svm::OPEN_SLOT_WINDOW`] slots ago, the channel account is left marked distributed with
/// its rent in it, for [`reclaim`] later; past the window it is deleted at once.
pub fn distribute(seeds: &ChannelSeeds, pay_to: &Address, token_program: &Address, treasury_owner: &Address) -> Instruction {
    let channel = svm::channel_id(seeds);
    let ata = |owner: &Address| svm::associated_token_account(owner, &seeds.mint, token_program);
    let mut data = vec![IX_DISTRIBUTE];
    entries(&mut data, &[(*pay_to, svm::FULL_SHARE_BPS)]);
    Instruction {
        program: program(),
        accounts: vec![
            AccountMeta::writable(channel),
            AccountMeta::writable(seeds.payer),
            AccountMeta::writable(seeds.fee_payer), // rent payer
            AccountMeta::writable(ata(&channel)),
            AccountMeta::writable(ata(&seeds.payer)),
            AccountMeta::writable(ata(&seeds.fee_payer)), // payee's (it has no share)
            AccountMeta::writable(ata(treasury_owner)),
            AccountMeta::readonly(seeds.mint),
            AccountMeta::readonly(*token_program),
            AccountMeta::readonly(event_authority()),
            AccountMeta::readonly(program()),
            // One account per recipient, in the order of the entries.
            AccountMeta::writable(ata(pay_to)),
        ],
        data,
    }
}

/// The buyer takes back what is unspent from a sealed channel (`withdraw_payer`, instruction 8:
/// payer signs; channel, escrow and the payer's token account writable; mint and token program).
/// Only the payer may send it, once; the refund goes to its own token account, which must exist
/// and be usable (make it first with [`create_token_account`]). Unlike a sealed [`distribute`], it
/// never sends the refund to the treasury (Cantina 3.1.4). The channel stays sealed until a
/// `distribute`, which then pays out and closes without a refund leg.
pub fn withdraw_payer(seeds: &ChannelSeeds, token_program: &Address) -> Instruction {
    let channel = svm::channel_id(seeds);
    Instruction {
        program: program(),
        accounts: vec![
            AccountMeta::signer(seeds.payer),
            AccountMeta::writable(channel),
            AccountMeta::writable(svm::associated_token_account(&channel, &seeds.mint, token_program)),
            AccountMeta::writable(svm::associated_token_account(&seeds.payer, &seeds.mint, token_program)),
            AccountMeta::readonly(seeds.mint),
            AccountMeta::readonly(*token_program),
        ],
        data: vec![IX_WITHDRAW_PAYER],
    }
}

/// Return a finished channel's rent to whoever paid it. Anyone may send it.
pub fn reclaim(channel: &Address, rent_payer: &Address) -> Instruction {
    Instruction { program: program(), accounts: vec![AccountMeta::writable(*channel), AccountMeta::writable(*rent_payer)], data: vec![IX_RECLAIM] }
}

/// Make `owner`'s associated token account for `mint`, paid by `funder`, or do nothing when it
/// exists (the associated-token program's `CreateIdempotent`, instruction 1: funder, account,
/// owner, mint, system program, token program). Safe to put before a [`withdraw_payer`] whose
/// buyer closed its account (G6); the funder pays its rent ([`super::rpc::Rpc::token_account_rent`]).
pub fn create_token_account(funder: &Address, owner: &Address, mint: &Address, token_program: &Address) -> Instruction {
    Instruction {
        program: a(svm::ASSOCIATED_TOKEN_PROGRAM),
        accounts: vec![
            AccountMeta::writable_signer(*funder),
            AccountMeta::writable(svm::associated_token_account(owner, mint, token_program)),
            AccountMeta::readonly(*owner),
            AccountMeta::readonly(*mint),
            AccountMeta::readonly(a(SYSTEM_PROGRAM)),
            AccountMeta::readonly(*token_program),
        ],
        data: vec![1],
    }
}

pub fn compute_unit_limit(units: u32) -> Instruction {
    let mut data = vec![2u8];
    data.extend_from_slice(&units.to_le_bytes());
    Instruction { program: a(COMPUTE_BUDGET_PROGRAM), accounts: vec![], data }
}
pub fn compute_unit_price(micro_lamports: u64) -> Instruction {
    let mut data = vec![3u8];
    data.extend_from_slice(&micro_lamports.to_le_bytes());
    Instruction { program: a(COMPUTE_BUDGET_PROGRAM), accounts: vec![], data }
}
pub fn memo(text: &str) -> Instruction {
    Instruction { program: a(MEMO_PROGRAM), accounts: vec![], data: text.as_bytes().to_vec() }
}

// ── the buyer's setup transactions ──

/// What a setup transaction does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Setup {
    /// Open the channel with this much in it.
    Open { deposit: u64 },
    /// Add this much to the open channel.
    TopUp { amount: u64 },
}

/// The buyer builds its setup transaction for `config` under `terms`: an optional compute limit,
/// the one `open` or `top_up`, a memo (`reference`: the seller's `extra.memo`, or else a fresh
/// random nonce of at least 16 bytes in hex), and for an open the memo that binds the channel to
/// the seller's receiver authorizer. The seller's fee payer pays; the buyer signs as payer.
pub fn setup_message(terms: &Terms, config: &Config, setup: Setup, reference: &str, recent_blockhash: [u8; 32]) -> Result<Message, String> {
    setup_message_with(terms, config, setup, reference, recent_blockhash, OPEN_COMPUTE_UNITS)
}

/// [`setup_message`] with a compute limit of `units` (a test's, to have an open run out).
pub(crate) fn setup_message_with(terms: &Terms, config: &Config, setup: Setup, reference: &str, recent_blockhash: [u8; 32], units: u32) -> Result<Message, String> {
    let mut ixs = vec![compute_unit_limit(units)];
    match setup {
        Setup::Open { deposit } => {
            ixs.push(open(&config.seeds, &terms.pay_to, deposit, terms.withdraw_delay, &terms.token_program));
            ixs.push(memo(reference));
            ixs.push(memo(&svm::binding_memo(&terms.receiver_authorizer)));
        }
        Setup::TopUp { amount } => {
            ixs.push(top_up(&config.seeds, amount, &terms.token_program));
            ixs.push(memo(reference));
        }
    }
    Message::compile(&terms.fee_payer, &ixs, recent_blockhash)
}

fn refuse(detail: impl Into<String>) -> Refusal {
    Refusal::new(code::SETUP_TRANSACTION, detail)
}

/// What a checked setup transaction is, so the seller can go on: the transaction (the buyer's
/// signature verified, the seller's place still empty), and what it does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedSetup {
    pub transaction: Transaction,
    pub setup: Setup,
}

/// Check a buyer's setup transaction before the seller signs it as fee payer. It must be exactly
/// the canonical form for this channel, these terms and this amount, and nothing more:
///
/// - version 0, no address tables, within the size limit;
/// - the fee payer is the seller's, and the only signers are the buyer and the seller;
/// - the buyer has already signed, validly;
/// - an optional compute-budget prefix within the caps, then exactly one `open` or `top_up` with
///   exactly the canonical accounts and arguments, then the memo(s), and nothing else;
/// - the seller's fee payer appears nowhere but as fee payer and in an open's two sponsor seats.
///
/// `expected_memo` is the seller's `extra.memo` when it gave one. `current_slot` bounds how old
/// an open's slot may be.
pub fn check_setup(transaction_base64: &str, terms: &Terms, config: &Config, amount: u64, expected_memo: Option<&str>, current_slot: u64) -> Result<CheckedSetup, Refusal> {
    check_setup_with(transaction_base64, terms, config, amount, expected_memo, current_slot, &Sponsoring::default())
}

/// [`check_setup`], with the seller's own compute and priority-fee limits (B5): a limit above
/// `sponsoring.max_compute_units`, a price above `sponsoring.max_micro_lamports`, or a price with no
/// limit (the runtime would then charge it on 200,000 units an instruction) is refused.
pub fn check_setup_with(transaction_base64: &str, terms: &Terms, config: &Config, amount: u64, expected_memo: Option<&str>, current_slot: u64, sponsoring: &Sponsoring) -> Result<CheckedSetup, Refusal> {
    let max_units = sponsoring.max_compute_units.min(MAX_COMPUTE_UNITS);
    let max_price = sponsoring.max_micro_lamports.min(MAX_MICRO_LAMPORTS_PER_UNIT);
    let tx = Transaction::from_base64(transaction_base64).map_err(refuse)?;
    let m = &tx.message;
    if m.version != Version::V0 {
        return Err(Refusal::new(code::TRANSACTION_VERSION, "only version-0 transactions are accepted"));
    }
    if m.lookups != 0 {
        return Err(refuse("the transaction uses an address table"));
    }
    let seeds = &config.seeds;
    if m.fee_payer() != &terms.fee_payer {
        return Err(refuse("the transaction's fee payer isn't this seller's"));
    }
    let mut signers: Vec<Address> = m.signers().to_vec();
    signers.sort();
    let mut wanted = vec![terms.fee_payer, seeds.payer];
    wanted.sort();
    if signers != wanted {
        return Err(refuse("the transaction must be signed by the buyer and this seller, and no one else"));
    }
    if !tx.signed_by(&seeds.payer) {
        return Err(refuse("the buyer hasn't signed the transaction"));
    }

    // The regions, in order: compute budget, the one channel instruction, the memos.
    let n = m.instructions.len();
    let (budget, memo_program, channels) = (a(COMPUTE_BUDGET_PROGRAM), a(MEMO_PROGRAM), program());
    let mut at = 0;
    let (mut seen_limit, mut seen_price) = (false, false);
    while at < n && m.instruction(at).program == budget {
        let ix = m.instruction(at);
        if !ix.accounts.is_empty() {
            return Err(refuse("a compute-budget instruction names accounts"));
        }
        match (ix.data.first(), ix.data.len()) {
            (Some(2), 5) if !seen_limit && !seen_price => {
                seen_limit = true;
                if u32::from_le_bytes(ix.data[1..5].try_into().expect("4 bytes")) > max_units {
                    return Err(refuse(format!("the transaction asks for more compute than this seller pays for ({max_units} units at most)")));
                }
            }
            (Some(3), 9) if !seen_price => {
                seen_price = true;
                if !seen_limit {
                    return Err(refuse("a priority fee needs a compute limit before it"));
                }
                if u64::from_le_bytes(ix.data[1..9].try_into().expect("8 bytes")) > max_price {
                    return Err(refuse(format!("the transaction's priority fee is above what this seller pays ({max_price} micro-lamports a unit at most)")));
                }
            }
            _ => return Err(refuse("the compute-budget prefix isn't one limit and then one price at most")),
        }
        at += 1;
    }
    if at >= n || m.instruction(at).program != channels {
        return Err(refuse("the transaction has no payment-channel instruction where one must be"));
    }
    let ix = m.instruction(at);
    let setup = match ix.data.first() {
        Some(&IX_OPEN) => {
            let want = open(seeds, &terms.pay_to, amount, terms.withdraw_delay, &terms.token_program);
            same_instruction(&ix, &want, &[seeds.payer_authorizer])?;
            // The program refuses a slot from the future or older than its window; refusing it
            // here spares the fee.
            if seeds.open_slot > current_slot || current_slot - seeds.open_slot > svm::OPEN_SLOT_WINDOW {
                return Err(refuse("the channel's open slot is outside the window the program accepts"));
            }
            Setup::Open { deposit: amount }
        }
        Some(&IX_TOP_UP) => {
            same_instruction(&ix, &top_up(seeds, amount, &terms.token_program), &[])?;
            Setup::TopUp { amount }
        }
        _ => return Err(refuse("the payment-channel instruction is neither open nor top_up")),
    };
    at += 1;

    // The suffix: memos only (this seller takes none of the optional Lighthouse instructions).
    let binding = svm::binding_memo(&terms.receiver_authorizer);
    let (mut bindings, mut references) = (0, Vec::new());
    while at < n {
        let ix = m.instruction(at);
        if ix.program != memo_program {
            return Err(refuse("the transaction has an instruction that isn't allowed"));
        }
        if !ix.accounts.is_empty() {
            return Err(refuse("a memo names accounts"));
        }
        if ix.data == binding.as_bytes() && matches!(setup, Setup::Open { .. }) {
            bindings += 1;
        } else {
            references.push(ix.data);
        }
        at += 1;
    }
    if matches!(setup, Setup::Open { .. }) && bindings != 1 {
        return Err(Refusal::new(code::RECEIVER_AUTHORIZER_MISMATCH, "an open must carry exactly one memo binding the channel to this seller's receiver authorizer"));
    }
    let [reference] = references.as_slice() else { return Err(refuse("the transaction must carry exactly one memo of its own")) };
    match expected_memo {
        Some(text) if reference.as_slice() != text.as_bytes() => return Err(refuse("the memo isn't the one asked for")),
        Some(_) => {}
        // With none asked for: a nonce of at least 16 bytes, as hex.
        None if reference.len() < 32 || reference.len() > 512 || !reference.iter().all(|b| b.is_ascii_hexdigit()) => return Err(refuse("the memo must be a random nonce of at least 16 bytes, in hex")),
        None => {}
    }

    // Every account the message names must be used by an instruction (the fee payer aside): a
    // key nobody uses would still be loaded, and locked for writing if listed as writable.
    for index in 1..m.keys.len() {
        let index = index as u8;
        if !m.instructions.iter().any(|c| c.program_index == index || c.accounts.contains(&index)) {
            return Err(refuse("the transaction names an account no instruction uses"));
        }
    }
    // The fee payer's key may be used nowhere but the two sponsor seats of an open. (The
    // instruction comparison above fixed those; here, that no program invoked is the fee payer
    // and that a top-up doesn't name it at all.)
    if m.instructions.iter().any(|c| m.keys[usize::from(c.program_index)] == terms.fee_payer) {
        return Err(refuse("the fee payer is invoked as a program"));
    }
    if matches!(setup, Setup::TopUp { .. }) && m.instructions.iter().any(|c| c.accounts.iter().any(|i| m.keys[usize::from(*i)] == terms.fee_payer)) {
        return Err(refuse("a top-up must not name the fee payer in any instruction"));
    }
    Ok(CheckedSetup { transaction: tx, setup })
}

/// `got` (from a peer's message) must be `want` (built here): the same program and data, and the
/// same accounts in the same order with exactly the privileges asked. Two widenings come from how
/// a message merges equal keys and are allowed: the payee seat (it is also the rent payer), and
/// any of `may_widen` that equals the payer.
fn same_instruction(got: &Instruction, want: &Instruction, may_widen: &[Address]) -> Result<(), Refusal> {
    if got.data != want.data {
        return Err(refuse("the instruction's arguments aren't the ones agreed (amount, salt, grace period, open slot or who is paid)"));
    }
    if got.accounts.len() != want.accounts.len() {
        return Err(refuse("the instruction doesn't name exactly the canonical accounts"));
    }
    let payer = want.accounts[0].key;
    for (i, (g, w)) in got.accounts.iter().zip(&want.accounts).enumerate() {
        if g.key != w.key {
            return Err(refuse(format!("account {i} of the instruction isn't the canonical one")));
        }
        let merged = want.accounts.iter().filter(|o| o.key == w.key).fold((false, false), |acc, o| (acc.0 | o.signer, acc.1 | o.writable));
        let widened_by_payer = may_widen.contains(&w.key) && w.key == payer;
        let allowed = (merged.0 || (widened_by_payer && want.accounts[0].signer), merged.1 || (widened_by_payer && want.accounts[0].writable));
        if (g.signer, g.writable) != allowed {
            return Err(refuse(format!("account {i} of the instruction has other privileges than the canonical form gives it")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::wire::tests::{key, offer, who};
    use super::super::wire::ChannelConfig;
    use super::*;

    const SLOT: u64 = 341_000_100;
    const NONCE: &str = "000102030405060708090a0b0c0d0e0f";

    fn setup() -> (Terms, Config) {
        let terms = offer(1_000).check().unwrap();
        let config = ChannelConfig::for_terms(&terms, &who(1), &who(2), 42, 341_000_000).check(&terms).unwrap();
        (terms, config)
    }
    fn signed(message: Message) -> String {
        let mut tx = Transaction::unsigned(message);
        // (A test transaction that doesn't ask the buyer to sign is left unsigned.)
        let _ = tx.sign(&key(1));
        tx.to_base64()
    }

    #[test]
    fn the_open_instruction_is_the_programs_layout() {
        let (terms, c) = setup();
        let ix = open(&c.seeds, &terms.pay_to, 100_000, 3_600, &terms.token_program);
        assert_eq!(ix.program.to_string(), PROGRAM_ID);
        // discriminator 1, salt, deposit, grace period (u32), open slot, then one entry: payTo, 10000.
        let mut data = vec![1u8];
        data.extend_from_slice(&42u64.to_le_bytes());
        data.extend_from_slice(&100_000u64.to_le_bytes());
        data.extend_from_slice(&3_600u32.to_le_bytes());
        data.extend_from_slice(&341_000_000u64.to_le_bytes());
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&terms.pay_to.0);
        data.extend_from_slice(&10_000u16.to_le_bytes());
        assert_eq!(ix.data, data);
        assert_eq!(ix.data.len(), 1 + 8 + 8 + 4 + 8 + 4 + 34);
        // The 14 accounts of the specification's table, in order, with its privileges.
        let token = terms.token_program;
        let want: Vec<(Address, bool, bool)> = vec![
            (who(1), true, true),
            (terms.fee_payer, true, true),
            (terms.fee_payer, false, false),
            (c.seeds.mint, false, false),
            (who(2), false, false),
            (c.id, false, true),
            (svm::associated_token_account(&who(1), &c.seeds.mint, &token), false, true),
            (svm::associated_token_account(&c.id, &c.seeds.mint, &token), false, true),
            (token, false, false),
            (a(SYSTEM_PROGRAM), false, false),
            (a(RENT_SYSVAR), false, false),
            (a(svm::ASSOCIATED_TOKEN_PROGRAM), false, false),
            (a("75c2huVzDW1Eq4kD86by5392sjdJzuAT195XNgP2f2tX"), false, false),
            (a(PROGRAM_ID), false, false),
        ];
        assert_eq!(ix.accounts.iter().map(|m| (m.key, m.signer, m.writable)).collect::<Vec<_>>(), want);
        // The payout the program will commit to is the one a channel account is checked against.
        assert_eq!(svm::distribution_hash(&[(terms.pay_to, 10_000)]), svm::whole_to(&terms.pay_to));
    }

    #[test]
    fn the_other_instructions_are_the_programs_layouts() {
        let (terms, c) = setup();
        let token = terms.token_program;
        let shape = |ix: &Instruction| (ix.data.clone(), ix.accounts.iter().map(|m| (m.signer, m.writable)).collect::<Vec<_>>());
        let (w, r, s, ws) = ((false, true), (false, false), (true, false), (true, true));
        let mut amount = vec![3u8];
        amount.extend_from_slice(&5_000u64.to_le_bytes());
        assert_eq!(shape(&top_up(&c.seeds, 5_000, &token)), (amount, vec![ws, w, w, w, r, r]));
        assert_eq!(shape(&request_close(&who(1), &c.id)), (vec![5], vec![s, w]));
        assert_eq!(shape(&seal(&c.id)), (vec![6], vec![w]));
        assert_eq!(shape(&reclaim(&c.id, &terms.fee_payer)), (vec![9], vec![w, w]));
        assert_eq!(shape(&withdraw_payer(&c.seeds, &token)), (vec![8], vec![s, w, w, w, r, r]));
        // Claiming: the chain's own signature check, then settle, which reads it.
        let sig = svm::sign_voucher(&key(2), &c.id, 5_000, 0);
        let claim = settle(&c.id, &who(2), 5_000, &sig).unwrap();
        assert_eq!(claim.len(), 2);
        let d = &claim[0].data;
        // The reference's TestBuildEd25519VerifyInstructionLayout, offset by offset.
        assert_eq!((claim[0].program, claim[0].accounts.len(), d.len()), (a(ED25519_PROGRAM), 0, 112 + 50));
        assert_eq!((d[0], &d[2..4], &d[6..8], &d[10..12], &d[12..14]), (1, &48u16.to_le_bytes()[..], &16u16.to_le_bytes()[..], &112u16.to_le_bytes()[..], &50u16.to_le_bytes()[..]));
        assert_eq!((&d[16..48], &d[112..]), (&who(2).0[..], &svm::voucher_message(&c.id, 5_000, 0)[..]));
        assert!(svm::verify_voucher(&bs58::encode(&d[48..112]).into_string(), &who(2), &c.id, 5_000, 0), "the bytes the chain checks are a valid voucher");
        assert_eq!(shape(&claim[1]), (vec![2], vec![w, r]));
        assert_eq!(claim[1].accounts[1].key, a(INSTRUCTIONS_SYSVAR));
        assert!(settle(&c.id, &who(2), 5_000, "nope").is_err());
        // Closing from the sponsor's seat, with and without a last voucher.
        let with = settle_and_seal(&terms.fee_payer, &c.id, Some((&who(2), 5_000, &sig))).unwrap();
        assert_eq!((with.len(), shape(&with[1])), (2, (vec![4, 1], vec![s, w, r])));
        let without = settle_and_seal(&terms.fee_payer, &c.id, None).unwrap();
        assert_eq!((without.len(), shape(&without[0])), (1, (vec![4, 0], vec![s, w, r])));
        // Paying out: the eleven fixed accounts, then the receiver's token account.
        let pay = distribute(&c.seeds, &terms.pay_to, &token, &a(TREASURY_OWNER_MAINNET));
        let mut data = vec![7u8];
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&terms.pay_to.0);
        data.extend_from_slice(&10_000u16.to_le_bytes());
        assert_eq!(shape(&pay), (data, vec![w, w, w, w, w, w, w, r, r, r, r, w]));
        let ata = |o: &Address| svm::associated_token_account(o, &c.seeds.mint, &token);
        assert_eq!(pay.accounts.iter().map(|m| m.key).collect::<Vec<_>>(), vec![c.id, who(1), terms.fee_payer, ata(&c.id), ata(&who(1)), ata(&terms.fee_payer), ata(&a(TREASURY_OWNER_MAINNET)), c.seeds.mint, token, event_authority(), a(PROGRAM_ID), ata(&terms.pay_to)]);
        assert_eq!((compute_unit_limit(120_000).data, compute_unit_price(7).data.len()), (vec![2, 0xc0, 0xd4, 0x01, 0x00], 9));
        // The treasury's token account, which distribute needs to exist (used on a test chain).
        let make = create_token_account(&terms.fee_payer, &a(TREASURY_OWNER_MAINNET), &c.seeds.mint, &token);
        assert_eq!((make.program, shape(&make)), (a(svm::ASSOCIATED_TOKEN_PROGRAM), (vec![1], vec![ws, w, r, r, r, r])));
        assert_eq!(make.accounts.iter().map(|m| m.key).collect::<Vec<_>>(), vec![terms.fee_payer, ata(&a(TREASURY_OWNER_MAINNET)), a(TREASURY_OWNER_MAINNET), c.seeds.mint, a(SYSTEM_PROGRAM), token]);
    }

    #[test]
    fn a_canonical_open_and_top_up_pass_the_sellers_check() {
        let (terms, c) = setup();
        let open_tx = signed(setup_message(&terms, &c, Setup::Open { deposit: 100_000 }, NONCE, [7; 32]).unwrap());
        let checked = check_setup(&open_tx, &terms, &c, 100_000, None, SLOT).unwrap();
        assert_eq!(checked.setup, Setup::Open { deposit: 100_000 });
        // The seller then signs its own place, and the transaction is complete and small enough.
        let mut tx = checked.transaction;
        assert!(!tx.fully_signed());
        tx.sign(&key(11)).unwrap();
        assert!(tx.fully_signed());
        assert!(tx.serialize().len() <= super::super::tx::MAX_TRANSACTION_BYTES, "{} bytes", tx.serialize().len());
        assert_eq!(tx.message.signers().len(), 2, "the buyer and the seller, no one else");
        // A top-up, with the seller's own memo.
        let top = signed(setup_message(&terms, &c, Setup::TopUp { amount: 50_000 }, "invoice-123", [7; 32]).unwrap());
        assert_eq!(check_setup(&top, &terms, &c, 50_000, Some("invoice-123"), SLOT).unwrap().setup, Setup::TopUp { amount: 50_000 });
        // The buyer's voucher key may be its wallet key: the merged privileges are allowed.
        let same_key = ChannelConfig::for_terms(&terms, &who(1), &who(1), 42, 341_000_000).check(&terms).unwrap();
        let tx = signed(setup_message(&terms, &same_key, Setup::Open { deposit: 100_000 }, NONCE, [7; 32]).unwrap());
        assert!(check_setup(&tx, &terms, &same_key, 100_000, None, SLOT).is_ok());
    }

    /// Build a setup transaction from instructions of the test's choosing, signed by the buyer.
    fn custom(terms: &Terms, ixs: &[Instruction]) -> String {
        signed(Message::compile(&terms.fee_payer, ixs, [7; 32]).unwrap())
    }

    #[test]
    fn anything_but_the_canonical_setup_is_refused_before_the_seller_signs() {
        let (terms, c) = setup();
        let good_open = || open(&c.seeds, &terms.pay_to, 100_000, terms.withdraw_delay, &terms.token_program);
        let binding = || memo(&svm::binding_memo(&terms.receiver_authorizer));
        let check = |tx: &str| check_setup(tx, &terms, &c, 100_000, None, SLOT);
        assert!(check(&custom(&terms, &[good_open(), memo(NONCE), binding()])).is_ok(), "no compute prefix is fine too");

        let system = a(SYSTEM_PROGRAM);
        // A transfer of the seller's SOL to the buyer, smuggled in beside a perfect open.
        let mut steal = vec![2u8, 0, 0, 0];
        steal.extend_from_slice(&1_000_000_000u64.to_le_bytes());
        let drain = Instruction { program: system, accounts: vec![AccountMeta::writable_signer(terms.fee_payer), AccountMeta::writable(who(1))], data: steal };
        let mut other_receiver = good_open();
        let n = other_receiver.data.len();
        other_receiver.data[n - 34..n - 2].copy_from_slice(&who(1).0);
        let mut split = good_open();
        split.data.truncate(split.data.len() - 38);
        entries(&mut split.data, &[(terms.pay_to, 5_000), (who(1), 5_000)]);
        let mut extra_account = good_open();
        extra_account.accounts.push(AccountMeta::writable(who(30)));
        let mut wrong_escrow = good_open();
        wrong_escrow.accounts[7] = AccountMeta::writable(who(30));
        let mut payee_swapped = good_open();
        payee_swapped.accounts[2] = AccountMeta::readonly(who(1));
        let mut trailing = good_open();
        trailing.data.push(0);
        let mut third_signer = good_open();
        third_signer.accounts[4] = AccountMeta::signer(who(2));
        let cases: Vec<(&str, Vec<Instruction>)> = vec![
            ("a drain before", vec![drain.clone(), good_open(), memo(NONCE), binding()]),
            ("a drain after", vec![good_open(), drain, memo(NONCE), binding()]),
            ("two opens", vec![good_open(), good_open(), memo(NONCE), binding()]),
            ("another receiver", vec![other_receiver, memo(NONCE), binding()]),
            ("a split payout", vec![split, memo(NONCE), binding()]),
            ("an extra account", vec![extra_account, memo(NONCE), binding()]),
            ("another escrow account", vec![wrong_escrow, memo(NONCE), binding()]),
            ("another payee", vec![payee_swapped, memo(NONCE), binding()]),
            ("trailing data", vec![trailing, memo(NONCE), binding()]),
            ("a third signer", vec![third_signer, memo(NONCE), binding()]),
            ("another deposit", vec![open(&c.seeds, &terms.pay_to, 100_001, terms.withdraw_delay, &terms.token_program), memo(NONCE), binding()]),
            ("a shorter grace period", vec![open(&c.seeds, &terms.pay_to, 100_000, 900, &terms.token_program), memo(NONCE), binding()]),
            ("no memo", vec![good_open(), binding()]),
            ("two memos", vec![good_open(), memo(NONCE), memo(NONCE), binding()]),
            ("a short nonce", vec![good_open(), memo("abcd"), binding()]),
            ("a memo that isn't hex", vec![good_open(), memo("this is not a nonce, it is a sentence"), binding()]),
            ("a memo before the open", vec![memo(NONCE), good_open(), binding()]),
            ("too much compute", vec![compute_unit_limit(400_001), good_open(), memo(NONCE), binding()]),
            ("too high a priority fee", vec![compute_unit_price(5_000_001), good_open(), memo(NONCE), binding()]),
            ("price before limit", vec![compute_unit_price(1), compute_unit_limit(1), good_open(), memo(NONCE), binding()]),
            ("two limits", vec![compute_unit_limit(1), compute_unit_limit(2), good_open(), memo(NONCE), binding()]),
            ("an unknown compute instruction", vec![Instruction { program: a(COMPUTE_BUDGET_PROGRAM), accounts: vec![], data: vec![1, 0, 0, 0, 0] }, good_open(), memo(NONCE), binding()]),
            ("a close instead", vec![request_close(&who(1), &c.id), memo(NONCE)]),
            // Any other program, even one given no accounts and data that reads like a nonce.
            ("a foreign program in the memo's place", vec![good_open(), Instruction { program: who(40), accounts: vec![], data: NONCE.as_bytes().to_vec() }, binding()]),
            ("nothing but memos", vec![memo(NONCE), binding()]),
        ];
        for (what, ixs) in &cases {
            let err = check(&custom(&terms, ixs)).expect_err(what);
            assert_eq!(err.code, code::SETUP_TRANSACTION, "{what}: {err}");
            // The rule that fires is the one the case is about, where two could.
            match *what {
                "a third signer" => assert!(err.detail.contains("no one else"), "{err}"),
                "a foreign program in the memo's place" => assert!(err.detail.contains("isn't allowed"), "{err}"),
                _ => {}
            }
        }
        // An account given more privileges than the canonical form (here the first read-only
        // account is listed as writable), with everything else right.
        let mut widened = Transaction::unsigned(setup_message(&terms, &c, Setup::Open { deposit: 100_000 }, NONCE, [7; 32]).unwrap());
        widened.message.readonly_unsigned -= 1;
        widened.sign(&key(1)).unwrap();
        assert!(check(&widened.to_base64()).unwrap_err().detail.contains("other privileges"));
        // An address table, on an otherwise perfect and buyer-signed transaction.
        let mut tabled = Transaction::unsigned(setup_message(&terms, &c, Setup::Open { deposit: 100_000 }, NONCE, [7; 32]).unwrap());
        tabled.sign(&key(1)).unwrap();
        let mut bytes = tabled.serialize();
        assert_eq!(bytes.pop(), Some(0));
        bytes.push(1);
        bytes.extend_from_slice(&[9u8; 32]);
        bytes.extend_from_slice(&[1, 0, 1, 1]);
        {
            use base64::Engine;
            let err = check(&base64::engine::general_purpose::STANDARD.encode(&bytes)).unwrap_err();
            assert!(err.detail.contains("address table"), "{err}");
        }
        // The binding memo missing, doubled, or naming another key: its own code.
        for (what, ixs) in [
            ("no binding", vec![good_open(), memo(NONCE)]),
            ("two bindings", vec![good_open(), memo(NONCE), binding(), binding()]),
        ] {
            assert_eq!(check(&custom(&terms, &ixs)).expect_err(what).code, code::RECEIVER_AUTHORIZER_MISMATCH, "{what}");
        }
        let foreign_binding = memo(&svm::binding_memo(&who(30)));
        // (A binding to another key reads as a second memo of the buyer's own: refused either way.)
        assert!(check(&custom(&terms, &[good_open(), memo(NONCE), foreign_binding])).is_err());

        // The buyer's signature missing or broken; another fee payer; a legacy message; an old slot.
        let unsigned = Transaction::unsigned(setup_message(&terms, &c, Setup::Open { deposit: 100_000 }, NONCE, [7; 32]).unwrap());
        assert!(check(&unsigned.to_base64()).unwrap_err().detail.contains("hasn't signed"));
        let mut flipped = unsigned.clone();
        flipped.sign(&key(1)).unwrap();
        flipped.message.recent_blockhash = [8; 32];
        assert!(check(&flipped.to_base64()).unwrap_err().detail.contains("hasn't signed"));
        let other_payer = signed(Message::compile(&who(1), &[good_open(), memo(NONCE), binding()], [7; 32]).unwrap());
        assert!(check(&other_payer).unwrap_err().detail.contains("fee payer"));
        let mut legacy = unsigned.clone();
        legacy.message.version = Version::Legacy;
        legacy.sign(&key(1)).unwrap();
        assert_eq!(check(&legacy.to_base64()).unwrap_err().code, code::TRANSACTION_VERSION);
        let good = signed(setup_message(&terms, &c, Setup::Open { deposit: 100_000 }, NONCE, [7; 32]).unwrap());
        assert!(check_setup(&good, &terms, &c, 100_000, None, 341_000_000 + svm::OPEN_SLOT_WINDOW).is_ok());
        assert!(check_setup(&good, &terms, &c, 100_000, None, 341_000_000 + svm::OPEN_SLOT_WINDOW + 1).is_err(), "the slot has aged out");
        assert!(check_setup(&good, &terms, &c, 100_000, None, 340_999_999).is_err(), "a slot from the future");
        // The right transaction for another amount, or with another memo than the one asked for.
        assert!(check_setup(&good, &terms, &c, 99_999, None, SLOT).is_err());
        assert!(check_setup(&good, &terms, &c, 100_000, Some("invoice-123"), SLOT).is_err());
        assert!(check("AAAA").is_err());

        // An account listed in the message that no instruction uses.
        let mut padded = Transaction::unsigned(setup_message(&terms, &c, Setup::Open { deposit: 100_000 }, NONCE, [7; 32]).unwrap());
        padded.message.keys.push(who(30));
        padded.message.readonly_unsigned += 1; // listed read-only, so nothing else about the message changes
        padded.sign(&key(1)).unwrap();
        assert!(check(&padded.to_base64()).unwrap_err().detail.contains("no instruction uses"));

        // A top-up may not name the fee payer anywhere, even in a memo-free, otherwise perfect form.
        let top = top_up(&c.seeds, 100_000, &terms.token_program);
        assert!(check_setup(&custom(&terms, &[top.clone(), memo(NONCE)]), &terms, &c, 100_000, None, SLOT).is_ok());
        let mut names_sponsor = top;
        names_sponsor.accounts.push(AccountMeta::readonly(terms.fee_payer));
        assert!(check_setup(&custom(&terms, &[names_sponsor, memo(NONCE)]), &terms, &c, 100_000, None, SLOT).is_err());
    }

    /// B5: the seller pays the fee of a buyer-written open or top-up, so it caps what the buyer may
    /// make it pay: a compute limit and a priority fee within its own ceilings, and no price
    /// without a limit. At the ceilings the most it pays in priority is 20,000 lamports.
    #[test]
    fn a_buyer_written_setup_may_not_ask_more_fee_than_the_seller_allows() {
        let (terms, c) = setup();
        let top = || top_up(&c.seeds, 1_000_000, &terms.token_program);
        let check = |ixs: &[Instruction], sponsoring: &Sponsoring| check_setup_with(&custom(&terms, ixs), &terms, &c, 1_000_000, None, SLOT, sponsoring);
        let ours = Sponsoring::default();
        assert_eq!((ours.max_compute_units, ours.max_micro_lamports), (200_000, 100_000));
        assert!(check(&[compute_unit_limit(200_000), compute_unit_price(100_000), top(), memo(NONCE)], &ours).is_ok(), "at the ceilings");
        assert!(check(&[compute_unit_limit(200_000), top(), memo(NONCE)], &ours).is_ok(), "a limit and no price");
        assert!(check(&[top(), memo(NONCE)], &ours).is_ok(), "neither");
        for (what, ixs) in [
            ("a limit over the seller's", vec![compute_unit_limit(200_001), top(), memo(NONCE)]),
            ("a price over the ceiling", vec![compute_unit_limit(18_000), compute_unit_price(100_001), top(), memo(NONCE)]),
            ("a price with no limit", vec![compute_unit_price(1), top(), memo(NONCE)]),
            ("the specification's maxima", vec![compute_unit_limit(MAX_COMPUTE_UNITS), compute_unit_price(MAX_MICRO_LAMPORTS_PER_UNIT), top(), memo(NONCE)]),
        ] {
            let err = check(&ixs, &ours).expect_err(what);
            assert_eq!(err.code, code::SETUP_TRANSACTION, "{what}");
        }
        assert!(check(&[compute_unit_limit(18_000), compute_unit_price(100_001), top(), memo(NONCE)], &ours).unwrap_err().detail.contains("100000 micro-lamports"));
        // A seller with a lower ceiling (its flag), and one that asks a higher one than the
        // specification allows: the specification still wins.
        let tight = Sponsoring { max_compute_units: 50_000, max_micro_lamports: 10 };
        assert!(check(&[compute_unit_limit(50_000), compute_unit_price(10), top(), memo(NONCE)], &tight).is_ok());
        assert!(check(&[compute_unit_limit(50_001), top(), memo(NONCE)], &tight).is_err());
        assert!(check(&[compute_unit_limit(50_000), compute_unit_price(11), top(), memo(NONCE)], &tight).is_err());
        let loose = Sponsoring { max_compute_units: u32::MAX, max_micro_lamports: u64::MAX };
        assert!(check(&[compute_unit_limit(MAX_COMPUTE_UNITS + 1), top(), memo(NONCE)], &loose).is_err());
        // The most a sponsored transaction can cost the seller in priority at our ceilings.
        assert_eq!(super::super::rpc::fee_allowance(1, SPONSORED_MAX_COMPUTE_UNITS, PRIORITY_FEE_CEILING_MICRO_LAMPORTS) - super::super::rpc::LAMPORTS_PER_SIGNATURE, 20_000);
        // This code's own buyer stays inside them.
        let own = signed(setup_message(&terms, &c, Setup::TopUp { amount: 1_000_000 }, NONCE, [7; 32]).unwrap());
        assert!(check_setup_with(&own, &terms, &c, 1_000_000, None, SLOT, &ours).is_ok());
    }

    /// Phase 4, final run (rig run 5, §5.1): an open costs 70,136 units plus 1,500 for each failed
    /// address-derivation try (the channel's, twice its escrow's, the payer's token account's), so
    /// at 120,000 about one open in 52,000 ran out. This code's own buyer asks the seller's
    /// sponsored cap on its open and top-up: every seller of this code takes it (v0.4.0's took up to
    /// the specification's 400,000), and it costs the seller nothing more, as no price is set.
    #[test]
    fn the_buyers_own_open_and_top_up_ask_the_sellers_sponsored_cap() {
        let (terms, c) = setup();
        let ours = Sponsoring::default();
        for (what, setup, amount) in [("open", Setup::Open { deposit: 100_000 }, 100_000), ("top-up", Setup::TopUp { amount: 50_000 }, 50_000)] {
            let m = setup_message(&terms, &c, setup, NONCE, [7; 32]).unwrap();
            let budget: Vec<Instruction> = (0..m.instructions.len()).map(|i| m.instruction(i)).filter(|ix| ix.program == a(COMPUTE_BUDGET_PROGRAM)).collect();
            assert_eq!(budget.len(), 1, "{what}: a limit and no price, so the seller pays the two signatures only");
            assert_eq!(budget[0].data[0], 2, "{what}: SetComputeUnitLimit");
            let limit = u32::from_le_bytes(budget[0].data[1..5].try_into().unwrap());
            assert_eq!(limit, SPONSORED_MAX_COMPUTE_UNITS, "{what}");
            // 86 failed tries still fit (an open past it: about 1 in 5 × 10¹² at ½ a try).
            assert!(70_136 + 1_500 * 86 <= limit, "{what}");
            assert!(check_setup_with(&signed(m), &terms, &c, amount, None, SLOT, &ours).is_ok(), "{what}: within the seller's own check");
        }
        // Were a price set, the seller's fee ceiling still holds at this limit: 20,000 lamports.
        assert_eq!(super::super::rpc::fee_allowance(1, OPEN_COMPUTE_UNITS, PRIORITY_FEE_CEILING_MICRO_LAMPORTS) - super::super::rpc::LAMPORTS_PER_SIGNATURE, 20_000);
    }

    /// The two instructions the buyer's own exit (G6) needs, against the program's layouts
    /// (`withdraw_payer.rs`: payer, channel, channel token account, payer token account, mint,
    /// token program; the associated-token program's `CreateIdempotent` = 1).
    #[test]
    fn the_buyers_exit_instructions_are_the_programs_layouts() {
        let (terms, c) = setup();
        let token = terms.token_program;
        let ata = |o: &Address| svm::associated_token_account(o, &c.seeds.mint, &token);
        let w = withdraw_payer(&c.seeds, &token);
        assert_eq!((w.program, w.data.clone()), (a(PROGRAM_ID), vec![8]));
        assert_eq!(w.accounts.iter().map(|m| (m.key, m.signer, m.writable)).collect::<Vec<_>>(), vec![(c.seeds.payer, true, false), (c.id, false, true), (ata(&c.id), false, true), (ata(&c.seeds.payer), false, true), (c.seeds.mint, false, false), (token, false, false)]);
        let make = create_token_account(&c.seeds.payer, &c.seeds.payer, &c.seeds.mint, &token);
        assert_eq!((make.program, make.data.clone()), (a(svm::ASSOCIATED_TOKEN_PROGRAM), vec![1]), "CreateIdempotent, not Create (0)");
        assert_eq!(make.accounts[1].key, ata(&c.seeds.payer));
        // Both fit one transaction with seal, paid by the buyer.
        let m = Message::compile(&c.seeds.payer, &[compute_unit_limit(80_000), compute_unit_price(PRIORITY_FEE_CEILING_MICRO_LAMPORTS), seal(&c.id), make, w], [7; 32]).unwrap();
        assert!(Transaction::unsigned(m).serialize().len() <= super::super::tx::MAX_TRANSACTION_BYTES);
    }
}
