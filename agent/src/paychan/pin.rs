//! Trust in the program (payment-channels Mainnet Beta, Phase 3; G4 and the stop switch; 23 Dec
//! 2026): one check, [`deposits_allowed`], that every new mainnet deposit (an open or a top-up) must
//! pass before anything is signed. Claims, payouts, closes and leaving never ask it.
//!
//! **The program pin (G4).** OpenHydra can't control the payment-channels program's upgrade key, so
//! it pins what was audited and refuses new deposits the moment that changes. Before a mainnet
//! deposit it reads two accounts and requires:
//! - the program account `CHNLx…GsX` owned by the upgradeable loader, naming its programData
//!   account [`MAINNET_PROGRAM_DATA`];
//! - programData's 45-byte header: loader state 3 (ProgramData), last-deploy slot
//!   [`MAINNET_DEPLOY_SLOT`], an upgrade authority, and that it is [`MAINNET_AUTHORITY`];
//! - the code's hash, by solana-verify's rule ([`code_hash`]: SHA-256 of programData from byte 45,
//!   every trailing zero byte removed) equal to [`MAINNET_CODE_HASH`], the hash of a verified rebuild
//!   of the audited commit `0c07d575` (docs/plans-2026-12-23/VERIFIED-BUILD-1223.md). The plain hash
//!   of those bytes (`e85f751c…`) is a different number and is not accepted.
//!
//! Any upgrade changes the slot, so the header alone catches one; the hash proves which bytes are
//! there. Both are checked on every read: the read brings the whole account anyway (66,285 bytes),
//! and hashing it takes microseconds. A new pin ships only in an OpenHydra release, after a review of
//! the new program version.
//!
//! **Devnet has no pin.** Devnet runs a different build of the program (audit §0), which the
//! Foundation may redeploy at any time, and devnet money is test money: a devnet pin would break the
//! devnet app on every devnet redeploy and protect nothing. The stop switch's devnet flag still
//! applies there ([`crate::bootstrap_list::DepositNetwork::Devnet`]).
//!
//! **When it is checked.** Before each open or top-up ([`deposits_allowed`]) and once at start
//! ([`at_start`], for an early warning). A pass is kept for [`PIN_FOR`] (2 minutes), a refusal never:
//! a burst (an open and its first top-up, a retry after a lost reply, opens to several providers in a
//! row) costs one read pair, while an upgrade is noticed within 2 minutes of the next deposit after
//! it. The deposit caps bound what an upgrade landing inside that window could reach.
//!
//! **The stop switch and freshness** live in OpenHydra's signed bootstrap list
//! ([`crate::bootstrap_list::deposit_check`]): new mainnet deposits need the list fetched or
//! revalidated within 24 hours, its signature under 30 days old, and no stop flag. It is checked
//! first: it needs no chain read.
//!
//! Reading the chain goes through [`ProgramReader`] (one call: an account's owner and data), so any
//! RPC client fits; [`super::rpc::Rpc`] implements it.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use super::rpc::{Post, Rpc};
use super::svm::{self, Address};
use crate::bootstrap_list::{DepositNetwork, ListRefusal};

/// The BPF upgradeable loader: owner of the program and programData accounts.
pub const UPGRADEABLE_LOADER: &str = "BPFLoaderUpgradeab1e11111111111111111111111";
/// Mainnet's programData account for [`svm::PROGRAM_ID`].
pub const MAINNET_PROGRAM_DATA: &str = "CghQXkmw2F6p1exMETiZdNeUx9QGraWsNZ4eom1Cuiw1";
/// The last-deploy slot in mainnet's programData header (the deploy of `0c07d575`).
pub const MAINNET_DEPLOY_SLOT: u64 = 431_447_053;
/// The upgrade authority in mainnet's programData header.
pub const MAINNET_AUTHORITY: &str = "DXtFpbPjcn2hxPnw79x1Pfoj35vXh5AsWBkS37YnXMVv";
/// [`code_hash`] of mainnet's programData: solana-verify's `get-program-hash`, equal to
/// `get-executable-hash` of the verified rebuild of `0c07d575` with the `mainnet-beta` feature.
pub const MAINNET_CODE_HASH: &str = "afe23e2373acb36fa7317b7044beb07d785c2dacd5e0a494586cbabaa67485f2";
/// The programData header: u32 state, u64 slot, Option<Pubkey> (1 + 32).
pub const HEADER_LEN: usize = 45;
/// How long a passed pin check is kept (see the module notes).
pub const PIN_FOR: Duration = Duration::from_secs(2 * 60);

/// What a deposit is checked against: the program's accounts as audited.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pin {
    pub program: Address,
    pub program_data: Address,
    pub deploy_slot: u64,
    pub authority: Address,
    pub code_hash: [u8; 32],
}

impl Pin {
    /// The production pin: mainnet's program as verified on 23 Dec 2026.
    pub fn mainnet() -> Pin {
        let a = |t: &str| Address::parse(t).expect("a constant address");
        let mut code_hash = [0u8; 32];
        hex::decode_to_slice(MAINNET_CODE_HASH, &mut code_hash).expect("a constant hash");
        Pin { program: a(svm::PROGRAM_ID), program_data: a(MAINNET_PROGRAM_DATA), deploy_slot: MAINNET_DEPLOY_SLOT, authority: a(MAINNET_AUTHORITY), code_hash }
    }
}

/// solana-verify's program hash: SHA-256 of programData after its 45-byte header, with every
/// trailing zero byte removed (`get_program_hash` → `get_binary_hash`). None when the account is no
/// longer than its header. An extension (which only appends zeros) leaves it unchanged.
pub fn code_hash(program_data: &[u8]) -> Option<[u8; 32]> {
    let code = program_data.get(HEADER_LEN..)?;
    let end = code.iter().rposition(|b| *b != 0).map_or(0, |i| i + 1);
    Some(Sha256::digest(&code[..end]).into())
}

/// What differs from the pin. Each says, in a user's words, what changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Change {
    /// The program account is gone.
    NoProgram,
    /// The program account isn't the upgradeable loader's, or isn't a program.
    NotAProgram,
    /// The program names another programData account.
    ProgramDataAddress,
    /// The programData account is gone, isn't the loader's, or isn't programData.
    NotProgramData,
    /// Another last-deploy slot: the program was upgraded (or extended).
    DeploySlot { found: u64 },
    /// Another upgrade authority, or none (the program was made immutable).
    Authority { found: Option<Address> },
    /// Other code bytes.
    Code,
}

impl Change {
    fn what(&self) -> &'static str {
        match self {
            Change::NoProgram => "the program is gone",
            Change::NotAProgram => "its program account is no longer a program",
            Change::ProgramDataAddress => "its code account moved",
            Change::NotProgramData => "its code account is no longer what it was",
            Change::DeploySlot { .. } => "it was redeployed",
            Change::Authority { .. } => "the key that may change it is different",
            Change::Code => "its code is different",
        }
    }

    fn code(&self) -> &'static str {
        match self {
            Change::NoProgram => "program_changed:no_program",
            Change::NotAProgram => "program_changed:not_a_program",
            Change::ProgramDataAddress => "program_changed:program_data_address",
            Change::NotProgramData => "program_changed:not_program_data",
            Change::DeploySlot { .. } => "program_changed:deploy_slot",
            Change::Authority { .. } => "program_changed:authority",
            Change::Code => "program_changed:code",
        }
    }
}

/// Check the program account and its programData account (each `(owner, data)`, None when there is
/// none) against `pin`: owner and type, the programData address, then the header field by field, then
/// the code hash. The first difference found.
pub fn check_accounts(pin: &Pin, program: Option<&(Address, Vec<u8>)>, program_data: Option<&(Address, Vec<u8>)>) -> Result<(), Change> {
    let loader = Address::parse(UPGRADEABLE_LOADER).expect("a constant address");
    let (owner, data) = program.ok_or(Change::NoProgram)?;
    // UpgradeableLoaderState::Program { programdata_address }: u32 2, then 32 bytes.
    if *owner != loader || data.len() < 36 || data[0..4] != 2u32.to_le_bytes() {
        return Err(Change::NotAProgram);
    }
    if data[4..36] != pin.program_data.0 {
        return Err(Change::ProgramDataAddress);
    }
    let (owner, data) = program_data.ok_or(Change::NotProgramData)?;
    if *owner != loader || data.len() < HEADER_LEN || data[0..4] != 3u32.to_le_bytes() {
        return Err(Change::NotProgramData);
    }
    let slot = u64::from_le_bytes(data[4..12].try_into().expect("8 bytes"));
    if slot != pin.deploy_slot {
        return Err(Change::DeploySlot { found: slot });
    }
    let authority = match data[12] {
        1 => Some(Address(data[13..45].try_into().expect("32 bytes"))),
        _ => None,
    };
    if authority != Some(pin.authority) {
        return Err(Change::Authority { found: authority });
    }
    if code_hash(data) != Some(pin.code_hash) {
        return Err(Change::Code);
    }
    Ok(())
}

/// Reading an account from a Solana node: its owner and data, None when there is no account. The
/// one chain read the pin needs; [`Rpc`] implements it, and tests use their own.
pub trait ProgramReader {
    fn read_account(&self, address: &Address) -> Result<Option<(Address, Vec<u8>)>, String>;
}

impl<P: Post> ProgramReader for Rpc<P> {
    fn read_account(&self, address: &Address) -> Result<Option<(Address, Vec<u8>)>, String> {
        Ok(self.account(address)?.map(|a| (a.owner, a.data)))
    }
}

/// What a step with a channel is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// New money into a new channel.
    Open,
    /// New money into a channel there is.
    TopUp,
    /// The seller claims what vouchers allow.
    Claim,
    /// Claimed money paid out.
    Payout,
    /// A cooperative close (the rest back to the buyer).
    Close,
    /// The buyer leaving on its own, after the grace period.
    Leave,
}

impl Action {
    /// Whether this puts new money in. Only these are ever refused.
    pub fn is_deposit(self) -> bool {
        matches!(self, Action::Open | Action::TopUp)
    }
}

/// Why a new deposit is refused. [`std::fmt::Display`] is a sentence for the user (no RPC address,
/// key or internal detail); [`Refusal::code`] is stable for the app and the API.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The program differs from the pin.
    ProgramChanged(Change),
    /// The program couldn't be read (the Solana node didn't answer, or answered nonsense).
    ProgramUnreadable,
    /// The signed list says no (stop flag, stale, unreachable, expired).
    List(ListRefusal),
    /// Not Solana mainnet or devnet.
    UnknownNetwork,
}

impl Refusal {
    pub fn code(&self) -> &'static str {
        match self {
            Refusal::ProgramChanged(c) => c.code(),
            Refusal::ProgramUnreadable => "program_unreadable",
            Refusal::List(l) => l.code(),
            Refusal::UnknownNetwork => "unknown_network",
        }
    }
}

const EXITS_STILL_WORK: &str = "Channels you already have can still be paid out, closed and left.";

/// How every pin or list refusal of this node's own deposit starts ([`is_pause`]).
pub const PAUSED: &str = "New deposits are paused: ";

/// Whether `message` (a deposit's error) is this node's own pin or list refusal ([`Refusal`]'s
/// sentence): nothing was read past the check, and nothing was signed.
pub fn is_pause(message: &str) -> bool {
    message.starts_with(PAUSED)
}

impl Refusal {
    /// The refusal in a seller's answer to a buyer's deposit (x402 `errorReason`, after
    /// `deposits_paused: `): said from the buyer's side ("this provider…"), with no address, key
    /// or URL. The buyer's node shows it as "the provider refused the deposit: …".
    pub fn to_buyer(&self) -> String {
        let why = match self {
            Refusal::ProgramChanged(c) => format!("the payment-channels program on Solana mainnet has changed since its version of OpenHydra was checked against it ({})", c.what()),
            Refusal::ProgramUnreadable => "it couldn't check the payment-channels program on Solana mainnet just now; try again in a minute".to_string(),
            Refusal::List(ListRefusal::NotWatched) => "it doesn't fetch OpenHydra's signed network list, which new mainnet deposits need".to_string(),
            Refusal::List(l) => l.to_string(),
            Refusal::UnknownNetwork => "it isn't on Solana mainnet or devnet".to_string(),
        };
        format!("new deposits are paused at this provider: {why}. Channels you already have with it can still be paid out, closed and left.")
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::ProgramChanged(c) => write!(
                f,
                "{PAUSED}the payment-channels program on Solana mainnet has changed since this version of OpenHydra was checked against it ({}). {EXITS_STILL_WORK}",
                c.what()
            ),
            Refusal::ProgramUnreadable => {
                write!(f, "{PAUSED}the payment-channels program on Solana mainnet couldn't be checked just now (the Solana node didn't answer). Try again in a minute. {EXITS_STILL_WORK}")
            }
            Refusal::List(l) => write!(f, "{PAUSED}{l}. {EXITS_STILL_WORK}"),
            Refusal::UnknownNetwork => write!(f, "New deposits are refused: that isn't Solana mainnet or devnet."),
        }
    }
}

/// The answer for a deposit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Deposits {
    Allowed,
    Refused(Refusal),
}

impl Deposits {
    pub fn is_allowed(&self) -> bool {
        matches!(self, Deposits::Allowed)
    }

    /// `Ok(())`, or the refusal's sentence (for a call site that returns `Result<_, String>`).
    pub fn into_result(self) -> Result<(), String> {
        match self {
            Deposits::Allowed => Ok(()),
            Deposits::Refused(r) => Err(r.to_string()),
        }
    }
}

/// A passed pin check, kept for [`PIN_FOR`].
#[derive(Debug, Default)]
pub struct PinCache {
    passed_at: Option<Instant>,
}

impl PinCache {
    pub const fn new() -> PinCache {
        PinCache { passed_at: None }
    }

    /// Check `pin` through `reader` at `now`, unless a pass is younger than [`PIN_FOR`]. Only a pass
    /// is kept: after a refusal the next deposit reads again.
    pub fn check<R: ProgramReader + ?Sized>(&mut self, pin: &Pin, reader: &R, now: Instant) -> Result<(), Refusal> {
        if self.passed_at.is_some_and(|t| now.saturating_duration_since(t) < PIN_FOR) {
            return Ok(());
        }
        self.passed_at = None;
        let read = |a: &Address| {
            reader.read_account(a).map_err(|e| {
                tracing::warn!(error = %redact(&e), "payment channels: couldn't read the program to check it; new deposits refused for now");
                Refusal::ProgramUnreadable
            })
        };
        let program = read(&pin.program)?;
        let program_data = read(&pin.program_data)?;
        if let Err(change) = check_accounts(pin, program.as_ref(), program_data.as_ref()) {
            tracing::warn!(?change, "payment channels: the program differs from the pin; new mainnet deposits refused (claims and exits still work)");
            return Err(Refusal::ProgramChanged(change));
        }
        self.passed_at = Some(now);
        Ok(())
    }
}

/// Drop anything that looks like a URL from an error before it is logged (an RPC address can hold an
/// API key).
fn redact(e: &str) -> String {
    let (mut out, mut word) = (String::new(), String::new());
    let flush = |word: &mut String, out: &mut String| {
        out.push_str(if word.contains("://") { "<url>" } else { word.as_str() });
        word.clear();
    };
    for c in e.chars() {
        if c.is_whitespace() || c == '(' || c == ')' {
            flush(&mut word, &mut out);
            out.push(c);
        } else {
            word.push(c);
        }
    }
    flush(&mut word, &mut out);
    out
}

static CACHE: Mutex<PinCache> = Mutex::new(PinCache::new());

/// Which network a CAIP-2 id is, for deposits.
pub fn network_of(network: &str) -> Option<DepositNetwork> {
    match network {
        svm::NETWORK_MAINNET => Some(DepositNetwork::Mainnet),
        svm::NETWORK_DEVNET => Some(DepositNetwork::Devnet),
        _ => None,
    }
}

/// The check before every new deposit (an open or a top-up) on `network` (a CAIP-2 id): the signed
/// list first (stop flag; on mainnet also freshness and expiry), then, on mainnet, the program pin
/// through `reader`. Call it before anything is signed; on a refusal, sign nothing and show the
/// refusal's sentence. Never call it for claims, payouts, closes or leaving.
pub fn deposits_allowed<R: ProgramReader + ?Sized>(reader: &R, network: &str) -> Deposits {
    check(Action::Open, reader, network)
}

/// [`deposits_allowed`] for any step: a step that isn't a deposit is always allowed and reads
/// nothing.
pub fn check<R: ProgramReader + ?Sized>(action: Action, reader: &R, network: &str) -> Deposits {
    if !action.is_deposit() {
        return Deposits::Allowed;
    }
    let Some(net) = network_of(network) else { return Deposits::Refused(Refusal::UnknownNetwork) };
    if let Err(l) = crate::bootstrap_list::deposit_check(net) {
        return Deposits::Refused(Refusal::List(l));
    }
    if net != DepositNetwork::Mainnet {
        return Deposits::Allowed;
    }
    #[cfg(test)]
    {
        if let Some(r) = testing::check_with_thread_pin(reader) {
            return r.map_or_else(Deposits::Refused, |()| Deposits::Allowed);
        }
    }
    match CACHE.lock().unwrap_or_else(|e| e.into_inner()).check(&Pin::mainnet(), reader, Instant::now()) {
        Ok(()) => Deposits::Allowed,
        Err(r) => Deposits::Refused(r),
    }
}

/// At start, where a wallet for `network` is set up: the same check, logged, so a changed program or
/// a stale list is reported before anyone tries to deposit. Returns the answer for the app to show.
pub fn at_start<R: ProgramReader + ?Sized>(reader: &R, network: &str) -> Deposits {
    let d = deposits_allowed(reader, network);
    match &d {
        Deposits::Allowed => tracing::info!(network, "payment channels: new deposits allowed (program pin and signed list checked)"),
        Deposits::Refused(r) => tracing::warn!(network, code = r.code(), "payment channels: {r}"),
    }
    d
}

/// Test-only hooks (G4, test plan §3.0: injectable in `#[cfg(test)]` code only, never a runtime flag).
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        static PIN: RefCell<Option<(Pin, PinCache)>> = const { RefCell::new(None) };
    }

    /// On this thread, check mainnet deposits against `pin` (with a cache of its own) in place of the
    /// production pin; None: back to the production pin.
    pub(crate) fn use_pin_on_this_thread(pin: Option<Pin>) {
        PIN.with(|p| *p.borrow_mut() = pin.map(|pin| (pin, PinCache::new())));
    }

    pub(super) fn check_with_thread_pin<R: ProgramReader + ?Sized>(reader: &R) -> Option<Result<(), Refusal>> {
        PIN.with(|p| p.borrow_mut().as_mut().map(|(pin, cache)| cache.check(pin, reader, Instant::now())))
    }

    /// The pin and list hooks set on a thread, as a desk built there keeps them: a buyer's or a
    /// seller's deposit can run on another thread (a gateway's blocking pool, a provider's request
    /// handler), where the thread-local hooks of the test aren't set. [`Self::around`] sets them
    /// there for one check; a hook the running thread has set itself wins.
    #[derive(Clone, Debug, Default)]
    pub(crate) struct Hooks {
        pin: Option<Pin>,
        list: Option<Result<(), ListRefusal>>,
    }

    impl Hooks {
        /// The hooks set on this thread now.
        pub(crate) fn of_this_thread() -> Hooks {
            Hooks { pin: PIN.with(|p| p.borrow().as_ref().map(|(pin, _)| pin.clone())), list: crate::bootstrap_list::testing::verdict_on_this_thread() }
        }

        /// Run `f` with these hooks on this thread, each only where the thread has none of its own
        /// (a pin set here starts with an empty cache, so each check reads the chain).
        pub(crate) fn around<T>(&self, f: impl FnOnce() -> T) -> T {
            struct Undo(bool, bool);
            impl Drop for Undo {
                fn drop(&mut self) {
                    if self.0 {
                        use_pin_on_this_thread(None);
                    }
                    if self.1 {
                        crate::bootstrap_list::testing::set_verdict_on_this_thread(None);
                    }
                }
            }
            let set_pin = self.pin.is_some() && PIN.with(|p| p.borrow().is_none());
            let set_list = self.list.is_some() && crate::bootstrap_list::testing::verdict_on_this_thread().is_none();
            if set_pin {
                use_pin_on_this_thread(self.pin.clone());
            }
            if set_list {
                crate::bootstrap_list::testing::set_verdict_on_this_thread(self.list.clone());
            }
            let _undo = Undo(set_pin, set_list);
            f()
        }
    }

    /// The deploy slot of [`fake_program`].
    pub(crate) const FAKE_DEPLOY_SLOT: u64 = 7;

    /// A pretend mainnet program for fake chains (no real bytes): the program account and its
    /// programData account, each `(address, owner, data)`, at mainnet's addresses, with mainnet's
    /// authority, a deploy slot of [`FAKE_DEPLOY_SLOT`] and made-up code. [`fake_pin`] passes it.
    pub(crate) fn fake_program() -> [(Address, Address, Vec<u8>); 2] {
        let m = Pin::mainnet();
        let loader = Address::parse(UPGRADEABLE_LOADER).expect("a constant address");
        let mut program = 2u32.to_le_bytes().to_vec();
        program.extend_from_slice(&m.program_data.0);
        let mut data = 3u32.to_le_bytes().to_vec();
        data.extend_from_slice(&FAKE_DEPLOY_SLOT.to_le_bytes());
        data.push(1);
        data.extend_from_slice(&m.authority.0);
        data.extend((0..512u32).map(|i| (i % 251) as u8 | 1));
        data.extend_from_slice(&[0; 15]);
        [(m.program, loader, program), (m.program_data, loader, data)]
    }

    /// The pin of [`fake_program`].
    pub(crate) fn fake_pin() -> Pin {
        let [_, (_, _, data)] = fake_program();
        Pin { deploy_slot: FAKE_DEPLOY_SLOT, code_hash: code_hash(&data).expect("code after the header"), ..Pin::mainnet() }
    }

    /// [`fake_program`]'s programData with another upgrade authority: an upgrade the pin refuses.
    pub(crate) fn fake_program_data_with_authority(authority: &Address) -> (Address, Address, Vec<u8>) {
        let [_, (address, owner, mut data)] = fake_program();
        data[13..45].copy_from_slice(&authority.0);
        (address, owner, data)
    }

    /// On this thread, mainnet deposits are checked against [`fake_pin`] and the signed list
    /// allows them: for tests that open on "mainnet" over a fake chain holding [`fake_program`].
    pub(crate) fn allow_fake_mainnet_on_this_thread() {
        use_pin_on_this_thread(Some(fake_pin()));
        crate::bootstrap_list::testing::set_verdict_on_this_thread(Some(Ok(())));
    }

    /// The rig's clone-mode chain (`solana-test-validator --clone-upgradeable-program`): mainnet's
    /// bytes and authority, but the validator resets the deploy slot to 0. Test code only: no release
    /// path accepts slot 0.
    pub(crate) fn rig_clone_pin() -> Pin {
        Pin { deploy_slot: 0, ..Pin::mainnet() }
    }

    /// The pin of what `reader`'s chain holds now (the rig in pin mode, before it changes anything).
    pub(crate) fn pin_from_chain<R: ProgramReader + ?Sized>(reader: &R) -> Result<Pin, String> {
        let program = Address::parse(svm::PROGRAM_ID).expect("a constant address");
        let (_, p) = reader.read_account(&program)?.ok_or("no program account")?;
        let program_data = Address(p.get(4..36).ok_or("not a program account")?.try_into().expect("32 bytes"));
        let (_, d) = reader.read_account(&program_data)?.ok_or("no programData account")?;
        if d.len() < HEADER_LEN || d[12] != 1 {
            return Err("programData has no upgrade authority".into());
        }
        Ok(Pin {
            program,
            program_data,
            deploy_slot: u64::from_le_bytes(d[4..12].try_into().expect("8 bytes")),
            authority: Address(d[13..45].try_into().expect("32 bytes")),
            code_hash: code_hash(&d).ok_or("programData is only a header")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::collections::HashMap;

    fn a(t: &str) -> Address {
        Address::parse(t).unwrap()
    }

    /// An ELF-like body that ends in 15 zero bytes, as the real one does.
    fn code() -> Vec<u8> {
        let mut c: Vec<u8> = (0..2_000u32).map(|i| (i % 251) as u8 | 1).collect();
        c.extend_from_slice(&[0; 15]);
        c
    }

    fn header(state: u32, slot: u64, authority: Option<&Address>) -> Vec<u8> {
        let mut h = state.to_le_bytes().to_vec();
        h.extend_from_slice(&slot.to_le_bytes());
        match authority {
            Some(x) => {
                h.push(1);
                h.extend_from_slice(&x.0);
            }
            None => {
                h.push(0);
                h.extend_from_slice(&[0; 32]);
            }
        }
        h
    }

    /// A chain holding `program_data`'s header + `code()`, with a pin made for exactly it.
    struct Chain {
        accounts: HashMap<Address, (Address, Vec<u8>)>,
        reads: Cell<usize>,
        fail: Cell<bool>,
    }

    impl ProgramReader for Chain {
        fn read_account(&self, address: &Address) -> Result<Option<(Address, Vec<u8>)>, String> {
            self.reads.set(self.reads.get() + 1);
            if self.fail.get() {
                return Err("getAccountInfo: error sending request for url (https://rpc.example/?api-key=SECRET)".into());
            }
            Ok(self.accounts.get(address).cloned())
        }
    }

    fn loader() -> Address {
        a(UPGRADEABLE_LOADER)
    }

    fn program_account(pd: &Address) -> (Address, Vec<u8>) {
        let mut d = 2u32.to_le_bytes().to_vec();
        d.extend_from_slice(&pd.0);
        (loader(), d)
    }

    fn test_pin() -> Pin {
        Pin { code_hash: code_hash(&[header(3, 7, None), code()].concat()).unwrap(), deploy_slot: 7, ..Pin::mainnet() }
    }

    fn chain_with(program_data: Vec<u8>) -> Chain {
        let pin = Pin::mainnet();
        let accounts = HashMap::from([(pin.program, program_account(&pin.program_data)), (pin.program_data, (loader(), program_data))]);
        Chain { accounts, reads: Cell::new(0), fail: Cell::new(false) }
    }

    fn good_chain() -> Chain {
        chain_with([header(3, 7, Some(&a(MAINNET_AUTHORITY))), code()].concat())
    }

    fn checked(chain: &Chain, pin: &Pin) -> Result<(), Change> {
        let p = chain.accounts.get(&pin.program);
        let pd = chain.accounts.get(&pin.program_data);
        check_accounts(pin, p, pd)
    }

    /// The production pin holds the verified values exactly.
    #[test]
    fn the_production_pin_is_mainnets_verified_program() {
        let p = Pin::mainnet();
        assert_eq!(p.program.to_string(), "CHNLxYvVA28MJP9PrFuDXccuoGXAx7jBacfLEkahyGsX");
        assert_eq!(p.program_data.to_string(), "CghQXkmw2F6p1exMETiZdNeUx9QGraWsNZ4eom1Cuiw1");
        assert_eq!(p.deploy_slot, 431_447_053);
        assert_eq!(p.authority.to_string(), "DXtFpbPjcn2hxPnw79x1Pfoj35vXh5AsWBkS37YnXMVv");
        assert_eq!(hex::encode(p.code_hash), "afe23e2373acb36fa7317b7044beb07d785c2dacd5e0a494586cbabaa67485f2");
        assert_eq!(UPGRADEABLE_LOADER, "BPFLoaderUpgradeab1e11111111111111111111111");
        assert_eq!(PIN_FOR, Duration::from_secs(120));
    }

    /// A good chain passes; then each header field and the code, changed one at a time, fails with
    /// its own reason.
    #[test]
    fn each_header_field_is_checked_one_by_one() {
        let pin = test_pin();
        let auth = a(MAINNET_AUTHORITY);
        assert_eq!(checked(&good_chain(), &pin), Ok(()));
        let cases: Vec<(Vec<u8>, Change)> = vec![
            ([header(2, 7, Some(&auth)), code()].concat(), Change::NotProgramData),
            ([header(1, 7, Some(&auth)), code()].concat(), Change::NotProgramData),
            ([header(3, 8, Some(&auth)), code()].concat(), Change::DeploySlot { found: 8 }),
            ([header(3, 0, Some(&auth)), code()].concat(), Change::DeploySlot { found: 0 }),
            ([header(3, 7, None), code()].concat(), Change::Authority { found: None }),
            ([header(3, 7, Some(&a(svm::PROGRAM_ID))), code()].concat(), Change::Authority { found: Some(a(svm::PROGRAM_ID)) }),
            (header(3, 7, Some(&auth)), Change::Code),
            (header(3, 7, Some(&auth))[..44].to_vec(), Change::NotProgramData),
        ];
        for (data, want) in cases {
            assert_eq!(checked(&chain_with(data), &pin), Err(want.clone()), "{want:?}");
        }
        // One flipped code byte.
        let mut data = [header(3, 7, Some(&auth)), code()].concat();
        data[HEADER_LEN + 100] ^= 0x40;
        assert_eq!(checked(&chain_with(data), &pin), Err(Change::Code));
        // An authority Option tag of 1 with the right key passes only with tag 1.
        let mut data = [header(3, 7, Some(&auth)), code()].concat();
        data[12] = 2;
        assert_eq!(checked(&chain_with(data), &pin), Err(Change::Authority { found: None }));
        // The program account: gone, not the loader's, not a program, another programData.
        let mut c = good_chain();
        c.accounts.remove(&pin.program);
        assert_eq!(checked(&c, &pin), Err(Change::NoProgram));
        let mut c = good_chain();
        c.accounts.get_mut(&pin.program).unwrap().0 = a(svm::TOKEN_PROGRAM);
        assert_eq!(checked(&c, &pin), Err(Change::NotAProgram));
        let mut c = good_chain();
        c.accounts.get_mut(&pin.program).unwrap().1[0] = 3;
        assert_eq!(checked(&c, &pin), Err(Change::NotAProgram));
        let mut c = good_chain();
        c.accounts.insert(pin.program, program_account(&a(svm::TOKEN_PROGRAM)));
        assert_eq!(checked(&c, &pin), Err(Change::ProgramDataAddress));
        let mut c = good_chain();
        c.accounts.get_mut(&pin.program_data).unwrap().0 = a(svm::TOKEN_PROGRAM);
        assert_eq!(checked(&c, &pin), Err(Change::NotProgramData));
        let mut c = good_chain();
        c.accounts.remove(&pin.program_data);
        assert_eq!(checked(&c, &pin), Err(Change::NotProgramData));
    }

    /// solana-verify's rule: every trailing zero removed, so the 15 zeros that end the ELF don't
    /// count and an extension (more zeros) changes nothing; the plain hash of the same bytes is
    /// another number and is refused.
    #[test]
    fn the_hash_is_of_the_stripped_code_and_the_unstripped_hash_is_refused() {
        let auth = a(MAINNET_AUTHORITY);
        let data = [header(3, 7, Some(&auth)), code()].concat();
        let stripped = &code()[..code().len() - 15];
        assert_eq!(code_hash(&data), Some(Sha256::digest(stripped).into()));
        let plain: [u8; 32] = Sha256::digest(&data[HEADER_LEN..]).into();
        assert_ne!(code_hash(&data), Some(plain));
        // A pin holding the unstripped hash (the e85f751c… mistake) refuses the real bytes.
        let wrong = Pin { code_hash: plain, ..test_pin() };
        assert_eq!(checked(&chain_with(data.clone()), &wrong), Err(Change::Code));
        // Extended by 10,240 zero bytes: the same hash.
        let mut extended = data.clone();
        extended.extend_from_slice(&[0; 10_240]);
        assert_eq!(code_hash(&extended), code_hash(&data));
        // Only the header, or less: none.
        assert_eq!(code_hash(&data[..HEADER_LEN]), Some(Sha256::digest([]).into()));
        assert_eq!(code_hash(&data[..10]), None);
        // The production values: the recorded pair, from VERIFIED-BUILD-1223.md.
        assert_ne!(MAINNET_CODE_HASH, "e85f751cc886752d63d054c365bdd747d996f22dd48c30f3f1060532b2b25e17");
    }

    /// The rig's clone resets the slot to 0: the production pin refuses it (expected, documented);
    /// the test-only rig pin accepts the same bytes.
    #[test]
    fn the_rig_clone_fails_the_production_pin_and_passes_the_test_one() {
        let pin = testing::rig_clone_pin();
        assert_eq!((pin.deploy_slot, pin.authority, pin.code_hash), (0, Pin::mainnet().authority, Pin::mainnet().code_hash));
        let c = chain_with([header(3, 0, Some(&a(MAINNET_AUTHORITY))), code()].concat());
        assert_eq!(checked(&c, &Pin::mainnet()), Err(Change::DeploySlot { found: 0 }));
        assert_eq!(checked(&c, &Pin { code_hash: test_pin().code_hash, ..pin }), Ok(()));
    }

    /// A pass is kept for PIN_FOR, then read again; a refusal or a failed read is never kept.
    #[test]
    fn a_pass_is_kept_two_minutes_and_a_refusal_never() {
        let pin = test_pin();
        let chain = good_chain();
        let mut cache = PinCache::new();
        let t0 = Instant::now();
        assert_eq!(cache.check(&pin, &chain, t0), Ok(()));
        assert_eq!(chain.reads.get(), 2, "the program and its programData");
        assert_eq!(cache.check(&pin, &chain, t0 + Duration::from_secs(119)), Ok(()));
        assert_eq!(chain.reads.get(), 2, "kept");
        assert_eq!(cache.check(&pin, &chain, t0 + PIN_FOR), Ok(()));
        assert_eq!(chain.reads.get(), 4, "read again after two minutes");
        // The node fails: refused, and nothing kept.
        let t1 = t0 + PIN_FOR * 3;
        chain.fail.set(true);
        assert_eq!(cache.check(&pin, &chain, t1), Err(Refusal::ProgramUnreadable));
        chain.fail.set(false);
        assert_eq!(cache.check(&pin, &chain, t1 + Duration::from_secs(1)), Ok(()), "read again at once");
        // A change: refused every time (each read again).
        let changed = chain_with([header(3, 9, Some(&a(MAINNET_AUTHORITY))), code()].concat());
        let mut cache = PinCache::new();
        for i in 0..3 {
            assert_eq!(cache.check(&pin, &changed, t0 + Duration::from_secs(i)), Err(Refusal::ProgramChanged(Change::DeploySlot { found: 9 })));
        }
        assert_eq!(changed.reads.get(), 6);
    }

    /// The sentences say what happened and that exits still work, with no address, key or URL; codes
    /// are stable.
    #[test]
    fn refusals_are_plain_and_hold_no_secrets() {
        let rs = [
            Refusal::ProgramChanged(Change::Authority { found: None }),
            Refusal::ProgramChanged(Change::DeploySlot { found: 1 }),
            Refusal::ProgramChanged(Change::Code),
            Refusal::ProgramUnreadable,
            Refusal::List(ListRefusal::Stopped),
            Refusal::List(ListRefusal::Stale { checked_ago: Duration::from_secs(25 * 3600) }),
        ];
        for r in &rs {
            let s = r.to_string();
            assert!(s.starts_with("New deposits are paused: "), "{s}");
            assert!(s.ends_with(EXITS_STILL_WORK), "{s}");
            assert!(!s.contains("http") && !s.contains("CHNL") && !s.contains("DXtF") && !s.contains("CghQ"), "{s}");
        }
        assert_eq!(rs[0].code(), "program_changed:authority");
        assert_eq!(rs[3].code(), "program_unreadable");
        assert_eq!(Refusal::UnknownNetwork.code(), "unknown_network");
        assert_eq!(redact("getAccountInfo: error sending request for url (https://rpc.example/?api-key=SECRET)"), "getAccountInfo: error sending request for url (<url>)");
        assert_eq!(redact("no url here"), "no url here");
    }

    /// Exits are never refused and read nothing, whatever the list and the program say; deposits on
    /// mainnet are refused by a stale list before the chain is read, and by a changed program after.
    #[test]
    fn exits_are_allowed_when_deposits_are_refused() {
        let chain = chain_with([header(3, 9, None), code()].concat());
        chain.fail.set(true);
        crate::bootstrap_list::testing::set_verdict_on_this_thread(Some(Err(ListRefusal::Stopped)));
        for action in [Action::Claim, Action::Payout, Action::Close, Action::Leave] {
            assert_eq!(check(action, &chain, svm::NETWORK_MAINNET), Deposits::Allowed, "{action:?}");
            assert_eq!(check(action, &chain, svm::NETWORK_DEVNET), Deposits::Allowed, "{action:?}");
            assert_eq!(check(action, &chain, "eip155:8453"), Deposits::Allowed, "{action:?}");
        }
        assert_eq!(chain.reads.get(), 0, "exits read nothing");
        for action in [Action::Open, Action::TopUp] {
            assert_eq!(check(action, &chain, svm::NETWORK_MAINNET), Deposits::Refused(Refusal::List(ListRefusal::Stopped)));
        }
        assert_eq!(deposits_allowed(&chain, svm::NETWORK_MAINNET).into_result().unwrap_err(), Refusal::List(ListRefusal::Stopped).to_string());
        assert_eq!(chain.reads.get(), 0, "the list refuses before the chain is read");
        // The list allows: the changed program refuses (through the thread's pin, as a test sets it).
        crate::bootstrap_list::testing::set_verdict_on_this_thread(Some(Ok(())));
        testing::use_pin_on_this_thread(Some(test_pin()));
        chain.fail.set(false);
        assert_eq!(deposits_allowed(&chain, svm::NETWORK_MAINNET), Deposits::Refused(Refusal::ProgramChanged(Change::DeploySlot { found: 9 })));
        assert_eq!(check(Action::Close, &chain, svm::NETWORK_MAINNET), Deposits::Allowed);
        // The same program on devnet: no pin there.
        assert_eq!(deposits_allowed(&chain, svm::NETWORK_DEVNET), Deposits::Allowed);
        // An unknown network: refused.
        assert_eq!(deposits_allowed(&chain, "eip155:8453"), Deposits::Refused(Refusal::UnknownNetwork));
        // A good chain under the thread's pin: allowed.
        assert_eq!(deposits_allowed(&good_chain(), svm::NETWORK_MAINNET), Deposits::Allowed);
        assert!(at_start(&good_chain(), svm::NETWORK_MAINNET).is_allowed());
        testing::use_pin_on_this_thread(None);
        crate::bootstrap_list::testing::set_verdict_on_this_thread(None);
    }

    /// Without the thread's pin, the production pin is used (mainnet's slot): a chain made for the
    /// test pin is refused.
    #[test]
    fn without_a_test_pin_the_production_pin_decides() {
        crate::bootstrap_list::testing::set_verdict_on_this_thread(Some(Ok(())));
        let d = deposits_allowed(&good_chain(), svm::NETWORK_MAINNET);
        assert_eq!(d, Deposits::Refused(Refusal::ProgramChanged(Change::DeploySlot { found: 7 })));
        crate::bootstrap_list::testing::set_verdict_on_this_thread(None);
    }

    /// `pin_from_chain` reads what the chain holds.
    #[test]
    fn a_pin_from_the_chain_is_what_it_holds() {
        let p = testing::pin_from_chain(&good_chain()).unwrap();
        assert_eq!(p, Pin { deploy_slot: 7, code_hash: test_pin().code_hash, ..Pin::mainnet() });
        assert!(testing::pin_from_chain(&chain_with([header(3, 7, None), code()].concat())).is_err());
    }
}

/// G4 on the rig's pin-mode chain (test plan §3.12): the program changes under open channels; new
/// deposits are refused while claims, closes and leaving complete.
#[cfg(test)]
mod chain {
    use super::*;
    use crate::paychan::chain_test::{addr, fresh_key, world_with};
    use crate::paychan::tx::{AccountMeta, Instruction, Message, Transaction};
    use ed25519_dalek::SigningKey;

    const WAIT: Duration = Duration::from_secs(40);

    fn now_ms() -> u64 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64
    }

    fn send(rpc: &crate::paychan::chain_test::Node, payer: &SigningKey, signers: &[&SigningKey], ixs: &[Instruction]) -> Result<(), String> {
        let mut tx = Transaction::unsigned(Message::compile(&addr(payer), ixs, rpc.latest_blockhash()?)?);
        tx.sign(payer)?;
        for s in signers {
            tx.sign(s)?;
        }
        let id = rpc.send(&tx)?;
        rpc.confirm(&id, WAIT)
    }

    /// BPF upgradeable loader `SetAuthority` (instruction 4): programData, the current authority
    /// (signer), the new one.
    fn set_authority(pin: &Pin, current: &SigningKey, new: &Address) -> Instruction {
        Instruction {
            program: Address::parse(UPGRADEABLE_LOADER).unwrap(),
            accounts: vec![AccountMeta::writable(pin.program_data), AccountMeta::signer(addr(current)), AccountMeta::readonly(*new)],
            data: 4u32.to_le_bytes().to_vec(),
        }
    }

    /// `ExtendProgramChecked` (9: programData, program, authority, system program, payer) or, on a
    /// loader without it, `ExtendProgram` (6: the same without the authority).
    fn extend(pin: &Pin, authority: &SigningKey, payer: &Address, bytes: u32, checked: bool) -> Instruction {
        let mut data = (if checked { 9u32 } else { 6 }).to_le_bytes().to_vec();
        data.extend_from_slice(&bytes.to_le_bytes());
        let mut accounts = vec![AccountMeta::writable(pin.program_data), AccountMeta::writable(pin.program)];
        if checked {
            accounts.push(AccountMeta::signer(addr(authority)));
        }
        accounts.push(AccountMeta::readonly(Address::parse(crate::paychan::program::SYSTEM_PROGRAM).unwrap()));
        accounts.push(AccountMeta::writable_signer(*payer));
        Instruction { program: Address::parse(UPGRADEABLE_LOADER).unwrap(), accounts, data }
    }

    fn refused(what: &str, d: &Deposits) {
        match d {
            Deposits::Refused(r) => println!("REFUSAL | {what} | {} | {r}", r.code()),
            Deposits::Allowed => panic!("{what}: allowed after the program changed"),
        }
    }

    #[test]
    #[ignore = "needs a test Solana node in pin mode and about 17 minutes: set OPENHYDRA_SVM_TEST_RPC and OPENHYDRA_SVM_TEST_UPGRADE_AUTHORITY"]
    fn a_changed_program_stops_new_deposits_but_not_exits() {
        use crate::paychan::buyer::Buyer;
        use crate::paychan::seller::{Action as Desk, Offer, Seller};
        use crate::paychan::wallet::Wallet;
        let (Ok(url), Ok(key_file)) = (std::env::var("OPENHYDRA_SVM_TEST_RPC"), std::env::var("OPENHYDRA_SVM_TEST_UPGRADE_AUTHORITY")) else {
            println!("OPENHYDRA_SVM_TEST_RPC or OPENHYDRA_SVM_TEST_UPGRADE_AUTHORITY isn't set (pin mode only): nothing run");
            return;
        };
        let authority = Wallet::load(std::path::Path::new(&key_file)).unwrap().key().clone();
        let w = world_with(&url, false);
        // The list allows; the pin is what the chain holds now (not `world_with`'s clone-mode pin).
        crate::bootstrap_list::testing::set_verdict_on_this_thread(Some(Ok(())));
        testing::use_pin_on_this_thread(None);
        let pin = testing::pin_from_chain(&w.rpc).unwrap();
        assert_eq!(pin.authority, addr(&authority), "pin mode: the rig's own upgrade authority");
        assert_eq!(hex::encode(pin.code_hash), MAINNET_CODE_HASH, "mainnet's exact bytes");
        println!("PIN | slot {} | authority {} | hash {}", pin.deploy_slot, pin.authority, hex::encode(pin.code_hash));
        assert!(!deposits_allowed(&w.rpc, svm::NETWORK_MAINNET).is_allowed(), "the production pin refuses the rig (another slot and authority): expected");
        testing::use_pin_on_this_thread(Some(pin.clone()));
        assert_eq!(deposits_allowed(&w.rpc, svm::NETWORK_MAINNET), Deposits::Allowed);

        // Two channels with one seller each, opened while the pin holds; A is paid twice.
        let node = || Rpc::new(url.as_str(), crate::http::ReqwestClient::new().unwrap());
        let sign = |m: &[u8]| -> Result<[u8; 64], String> { Ok(ed25519_dalek::Signer::sign(&w.voucher_key, m).to_bytes()) };
        let pay_to = addr(&fresh_key());
        let offer = Offer { network: svm::NETWORK_MAINNET.into(), asset: w.mint, pay_to: Some(pay_to), withdraw_delay: 900, min_deposit: 100_000, claim_at: 1 };
        let seller_a = Seller::new(offer.clone(), Wallet::from_key(w.fee_payer.clone()), node(), None).unwrap();
        let seller_c = Seller::new(offer.clone(), Wallet::from_key(w.fee_payer.clone()), node(), None).unwrap();
        // D: its seller claims after the change and then is gone; the buyer leaves it alone and,
        // after the grace period, takes the rest back with seal + withdraw_payer (Phase 4 run, 24 Dec).
        let seller_d = Seller::new(offer.clone(), Wallet::from_key(w.fee_payer.clone()), node(), None).unwrap();
        let mut buyer = Buyer::new(Wallet::from_key(w.buyer.clone()), addr(&w.voucher_key), node(), None, svm::NETWORK_MAINNET.into(), w.mint).unwrap();
        let requirements = seller_a.requirements().clone();
        let mut open = |name: &str, seller: &Seller<crate::http::ReqwestClient>| {
            assert!(deposits_allowed(&w.rpc, svm::NETWORK_MAINNET).is_allowed());
            let pending = buyer.deposit(name, &requirements, 100_000).unwrap();
            let answer = seller.deposit(&pending.payload, now_ms());
            assert!(answer.success, "{:?}", answer.error_reason);
            Address::parse(&buyer.deposited(pending, &answer).unwrap().channel).unwrap()
        };
        let channel_a = open("a", &seller_a);
        let channel_c = open("c", &seller_c);
        let channel_d = open("d", &seller_d);
        // A top-up of A, signed by the buyer while the pin holds, for the seller to be asked after.
        let late_top_up = buyer.deposit("a", &requirements, 100_000).unwrap();
        for (name, seller, channel, charges) in [("a", &seller_a, channel_a, [351u64, 45]), ("c", &seller_c, channel_c, [700, 300]), ("d", &seller_d, channel_d, [250, 250])] {
            for charge in charges {
                let (_, t, voucher) = buyer.pay(name, charge, &sign).unwrap();
                seller.count_paid(seller.check_paid(&channel, charge, t, &voucher, now_ms()).unwrap()).unwrap();
                buyer.paid(name, t).unwrap();
            }
        }
        let before = w.tokens(&addr(&w.buyer));

        // The authority changes: slot and bytes stay, the header's authority doesn't.
        let second = fresh_key();
        send(&w.rpc, &w.funder, &[&authority], &[set_authority(&pin, &authority, &addr(&second))]).unwrap();
        let now = testing::pin_from_chain(&w.rpc).unwrap();
        assert_eq!((now.deploy_slot, now.code_hash, now.authority), (pin.deploy_slot, pin.code_hash, addr(&second)));
        // A pass kept from before would hide it for up to PIN_FOR: start the thread's cache afresh, as
        // a deposit PIN_FOR after the change would.
        testing::use_pin_on_this_thread(Some(pin.clone()));
        let d = check(Action::TopUp, &w.rpc, svm::NETWORK_MAINNET);
        assert_eq!(d, Deposits::Refused(Refusal::ProgramChanged(Change::Authority { found: Some(addr(&second)) })));
        refused("top-up of A after SetAuthority", &d);
        refused("open of B after SetAuthority", &check(Action::Open, &w.rpc, svm::NETWORK_MAINNET));
        // Through the desks: the buyer signs nothing, and the seller sponsors nothing (an older
        // buyer's top-up, signed before the change).
        let err = buyer.deposit("a", &requirements, 100_000).err().expect("the buyer refuses");
        assert!(is_pause(&err) && err.contains("the key that may change it is different"), "{err}");
        let err = buyer.deposit("b", &requirements, 100_000).err().expect("the buyer refuses an open");
        assert!(is_pause(&err), "{err}");
        let answer = seller_a.deposit(&late_top_up.payload, now_ms());
        let reason = answer.error_reason.clone().unwrap_or_default();
        assert!(!answer.success && reason.starts_with("deposits_paused: new deposits are paused at this provider"), "{reason}");
        println!("REFUSAL | the seller, an earlier-signed top-up of A | {reason}");
        assert_eq!(w.tokens(&addr(&w.buyer)), before, "nothing signed, nothing moved");

        // Exits: the seller claims A, the buyer closes A cooperatively, and leaves C on its own.
        assert_eq!(check(Action::Claim, &w.rpc, svm::NETWORK_MAINNET), Deposits::Allowed);
        assert_eq!(seller_a.look_after(now_ms()), vec![Desk::Claimed { channel: channel_a, settled: 396 }]);
        let answer = seller_a.refund(&channel_a, &addr(&w.voucher_key), None, now_ms());
        assert!(answer.success, "{:?}", answer.error_reason);
        buyer.refunded("a", &answer).unwrap();
        assert_eq!(w.tokens(&addr(&w.buyer)), before + 100_000 - 396, "A's rest is back");
        let id = w.rpc.airdrop(&addr(&w.buyer), 10_000_000).unwrap();
        w.rpc.confirm(&id, WAIT).unwrap();
        buyer.leave("c").unwrap();
        let actions = seller_c.look_after(now_ms());
        assert!(actions.contains(&Desk::Closed { channel: channel_c, settled: 1_000 }), "{actions:?}");
        buyer.finish_leaving("c").unwrap();
        assert_eq!(w.tokens(&addr(&w.buyer)), before + 200_000 - 396 - 1_000, "C's rest is back too");
        // D: claimed (and paid out) by its seller after the change; then the seller is gone and the
        // buyer leaves alone (request_close, an exit: not gated).
        assert_eq!(seller_d.look_after(now_ms()), vec![Desk::Claimed { channel: channel_d, settled: 500 }]);
        drop(seller_d);
        buyer.leave("d").unwrap();
        assert_eq!(buyer.views().len(), 1, "only D is left, and it is being left");

        // Extend the program by 10,240 bytes (the loader's least): a new deploy slot, more zeros; the
        // stripped hash stays (solana-verify's rule), the slot gives it away.
        let payer = addr(&w.funder);
        let extended = send(&w.rpc, &w.funder, &[&second], &[extend(&pin, &second, &payer, 10_240, true)])
            .or_else(|e| {
                println!("PIN | ExtendProgramChecked refused ({e}); trying ExtendProgram");
                send(&w.rpc, &w.funder, &[], &[extend(&pin, &second, &payer, 10_240, false)])
            });
        extended.unwrap();
        let after = testing::pin_from_chain(&w.rpc).unwrap();
        assert_ne!(after.deploy_slot, pin.deploy_slot);
        assert_eq!(after.code_hash, pin.code_hash, "trailing zeros don't count");
        testing::use_pin_on_this_thread(Some(Pin { authority: addr(&second), ..pin.clone() }));
        let d = deposits_allowed(&w.rpc, svm::NETWORK_MAINNET);
        assert_eq!(d, Deposits::Refused(Refusal::ProgramChanged(Change::DeploySlot { found: after.deploy_slot })));
        refused("open after ExtendProgram", &d);
        let err = buyer.deposit("e", &requirements, 100_000).err().expect("the buyer refuses an open after the extend");
        assert!(is_pause(&err), "{err}");

        // D's grace period over (900 s on the chain clock): the buyer's own finish seals, takes the
        // rest back with withdraw_payer and pays the seller its claim out, on the changed program.
        let started = std::time::Instant::now();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(20));
            match buyer.finish_leaving("d") {
                Ok(()) => break,
                Err(e) if e.starts_with("the grace period ends") => {}
                Err(e) => panic!("D's finish after the change: {e}"),
            }
            assert!(started.elapsed().as_secs() < 1_500, "the grace period should be over");
        }
        println!("PIN | D left alone and finished {} s after the extend", started.elapsed().as_secs());
        // Past the 1,500-slot window since its open, the distribute also closes the channel account
        // (all its rent back to the seller at once, as on 23 Dec); within it, D would read Distributed.
        let d_now = w.rpc.channel(&channel_d).unwrap().map(|c| c.status);
        assert!(matches!(d_now, None | Some(svm::ChannelStatus::Distributed)), "D closed: {d_now:?}");
        let escrow = w.rpc.token_account(&svm::associated_token_account(&channel_d, &w.mint, &Address::parse(svm::TOKEN_PROGRAM).unwrap())).unwrap();
        assert!(escrow.map_or(true, |t| t.2 == 0), "nothing left in D's escrow: {escrow:?}");
        assert_eq!(w.tokens(&addr(&w.buyer)), before + 300_000 - 396 - 1_000 - 500, "D's rest is back: every unclaimed micro-unit of A, C and D");
        assert_eq!(w.tokens(&pay_to), 396 + 1_000 + 500, "the sellers got exactly their claims");
        assert_eq!(buyer.views(), vec![]);

        // Leave the ledger's authority as the rig keeps it (its key file), so a re-run can start again.
        send(&w.rpc, &w.funder, &[&second], &[set_authority(&pin, &second, &addr(&authority))]).unwrap();
        testing::use_pin_on_this_thread(None);
        crate::bootstrap_list::testing::set_verdict_on_this_thread(None);
    }
}
