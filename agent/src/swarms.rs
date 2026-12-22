//! Agent-side swarm glue (M3): persist swarm state and drive the owner/member operations on top of
//! the pure credential crypto in [`openhydra_network::membership`]. The desktop calls these in-process
//! (like card import), so identity/path handling stays here.
//!
//! State lives under `~/.openhydra/swarms/<swarm_public_key>.json`, one file per swarm:
//! * **Owner** files hold the group **secret** key (0600), the approved-member list, and a revocation
//!   set. The secret NEVER leaves this file — it is not serialized into any credential, view, or log.
//! * **Member** files hold our credential + the swarm's public key (no secret).
//!
//! Enrollment is **offline copy/paste** for v1 (no wire protocol): a member exports an
//! [`EnrollmentRequest`] string, the owner approves it into a [`MembershipCredential`] string, the
//! member accepts that back. Every artifact is public; the group secret stays on the owner's machine.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};

use openhydra_network::identity::Identity;
use openhydra_network::keyset::{KeyChain, RevocationState};
use openhydra_network::membership::{
    credential_member_peer_id, generate_group_keypair_hex, key_fingerprint, keypair_public_hex,
    sign_credential_with_secret_hex, sign_enrollment_request, verify_credential_with,
    verify_enrollment_request, EnrollmentRequest, MembershipCredential, MembershipError, Trust, CAP_CONTROL, CAP_PROVIDE,
    CAP_SERVE, MEMBERSHIP_SCHEMA_VERSION,
};
use openhydra_network::swarm_blob::{open_sealed_secret, seal_secret_to_member, swarm_keys, SwarmKeys};
use openhydra_network::swarm_enroll::DeviceStatement;

/// Schema version for the on-disk swarm record.
const SWARM_RECORD_SCHEMA: u32 = 1;

/// Whether this node owns the swarm (holds the group key) or is a member of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwarmRole {
    Owner,
    Member,
}

/// An approved member, as the owner records it (owner-side only).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemberRecord {
    pub member_public_key: String,
    #[serde(default)]
    pub member_openhydra_peer_id: String,
    #[serde(default)]
    pub label: String,
    pub issued_at: u64,
    pub expires_at: u64,
    /// What the owner granted this key (0: an older record, before this was kept). A renewal grants
    /// no more than this.
    #[serde(default)]
    pub caps: u32,
    /// Whether the member's node may renew its credential on its own (off: a guest, until it expires).
    #[serde(default = "yes")]
    pub renewable: bool,
    /// When the owner revoked this key (unix ms); 0: a member. A revoked member's record is kept,
    /// marked (fix plan B, Sam 2 Dec 2026), so the owner can list who was revoked and later phases
    /// (device lookups, restore and upgrade) find it; its key stays in `revoked` and `revoked_log`,
    /// which is what refuses it.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub revoked_at: u64,
    /// The device this key joined as (its statement's hash, fix plan G, D6); "" for a member
    /// approved from a pasted request.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub device: String,
    /// What the owner granted beyond capabilities (fix plan J, F44): a renewal issues these, never
    /// what the presented credential says.
    #[serde(default, skip_serializing_if = "MemberClaims::is_empty")]
    pub claims: MemberClaims,
    /// A guest's (not renewable) credential has lapsed and the secret has moved for it (fix plan I,
    /// F48): it doesn't move again for the same lapse.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub lapse_rotated: bool,
    /// Fix plan H (H17): when this key first asked to be renewed while the owner's automatic renewal
    /// was off (0: it hasn't), for the owner to renew it by hand; cleared when renewed.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub renew_asked_at: u64,
    /// Fix plan H (H17): the owner renewed this key by hand: its next renewal is granted though
    /// automatic renewal is off (once).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub renew_once: bool,
}

/// A member's claims as the owner granted them (fix plan J): kept on its record, issued in every
/// credential for it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemberClaims {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub subject_id: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub teams: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data_classes: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub pool: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub region: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub quota_class: String,
}

impl MemberClaims {
    pub fn is_empty(&self) -> bool {
        *self == MemberClaims::default()
    }

    /// The claims `c` carries.
    pub fn of(c: &MembershipCredential) -> Self {
        MemberClaims {
            subject_id: c.subject_id.clone(),
            teams: c.teams.clone(),
            models: c.models.clone(),
            data_classes: c.data_classes.clone(),
            pool: c.pool.clone(),
            region: c.region.clone(),
            quota_class: c.quota_class.clone(),
        }
    }

    /// Put these claims on `c` (unsigned).
    fn apply(&self, c: &mut MembershipCredential) {
        c.subject_id = self.subject_id.clone();
        c.teams = self.teams.clone();
        c.models = self.models.clone();
        c.data_classes = self.data_classes.clone();
        c.pool = self.pool.clone();
        c.region = self.region.clone();
        c.quota_class = self.quota_class.clone();
    }
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

impl MemberRecord {
    /// Not revoked.
    pub fn is_active(&self) -> bool {
        self.revoked_at == 0
    }
}

/// What a backup held when it was made (fix plan I): a later move of the secret, the root or the key
/// set makes it stale.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackupMark {
    pub at_ms: u64,
    pub secret_epoch: u32,
    pub root: String,
    pub keyset_version: u64,
}

/// What an owner record being restored refuses to sign until it has caught up (fix plan I, D5).
pub const RESTORING: &str = "this swarm is being restored: it signs nothing until it has caught up with the swarm (a minute or two, online)";

/// Where an owner node said it is (fix plan A): the newest locator's sequence, addresses and end.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnerNodeSeen {
    pub seq: u64,
    #[serde(default)]
    pub addrs: Vec<String>,
    pub expires_at: u64,
}

/// One entry of an owner's revocation log (fix plan D4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevokedEntry {
    pub revoked_at: u64,
    /// After this (unix ms) no credential for the key can verify any more; 0: not known (kept for
    /// good).
    pub max_expiry: u64,
}

/// Earlier swarm secrets an owner keeps at most (members that far behind are told to re-join).
pub const MAX_PREV_SECRETS: usize = 16;
/// Revocations within this of a secret move are batched into one more move after it (F4).
pub const ROTATE_BATCH_MS: u64 = 60_000;

/// The on-disk swarm record (`~/.openhydra/swarms/<swarm_public_key>.json`). One struct covers both
/// roles; role-specific fields are optional and documented. **The owner's `group_secret_key` is the
/// only secret here and must never be serialized anywhere but this 0600 file.**
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwarmRecord {
    #[serde(default = "default_record_schema")]
    pub schema_version: u32,
    /// The swarm's Ed25519 group **public** key (hex) — the file key + trust anchor.
    pub swarm_public_key: String,
    /// Human label (owner-chosen; for a member, the label carried on the credential).
    #[serde(default)]
    pub label: String,
    pub role: SwarmRole,
    /// OWNER ONLY: the group **secret** key (hex). Present iff `role == Owner`. Never exported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_secret_key: Option<String>,
    /// OWNER ONLY (fix plan C): the secret of the swarm's current root after a root rotation (hex);
    /// none: the group key is still the root. Lists, key sets and notices are signed with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_secret: Option<String>,
    /// OWNER ONLY: approved members.
    #[serde(default)]
    pub members: Vec<MemberRecord>,
    /// OWNER ONLY: revoked member public keys (checked by `verify_credential`). Never pruned: the
    /// published list may leave out keys whose credentials have all lapsed, this set never does.
    #[serde(default)]
    pub revoked: BTreeSet<String>,
    /// OWNER ONLY (fix plan D4): when each key was revoked and the latest moment a credential for it
    /// could still verify (its own expiry, and the end of every issuing key valid then, plus the
    /// renewal grace). Keys with no entry (revoked before this was kept) are never pruned.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub revoked_log: BTreeMap<String, RevokedEntry>,
    /// MEMBER ONLY: our **serve** credential from the owner (bound to the consumer/serve identity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credential: Option<MembershipCredential>,
    /// MEMBER ONLY (M5 dedicated control identity): our **control** credential from the owner
    /// (`CAP_CONTROL`-only, bound to the *control* identity — a distinct key from `credential`'s). Held
    /// separately so a control action dials as the control key and never shares a PeerId with the
    /// running consumer gateway (review finding B6). Absent for serve-only members.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_credential: Option<MembershipCredential>,
    /// Our **Provide** credential (private swarms v2): bound to this node's *provider* key, it lets the
    /// provider serve the swarm's private models to its members and advertise them. The owner holds
    /// one too, issued to itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provide_credential: Option<MembershipCredential>,
    /// The swarm secret (hex) and its epoch: the owner makes it, a member opens it from its
    /// credential. It files and seals the swarm's blobs (adverts, lists); it never leaves this file
    /// except sealed to a member's key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swarm_secret: Option<String>,
    #[serde(default)]
    pub secret_epoch: u32,
    /// The swarm's key sets (issuing keys, rotations), newest last.
    #[serde(default, skip_serializing_if = "is_empty_chain")]
    pub keychain: KeyChain,
    /// The newest verified revocation list (the owner signs one at every revocation; members fetch it).
    #[serde(default, skip_serializing_if = "is_empty_revocations")]
    pub revocations: RevocationState,
    /// OWNER ONLY (online enrollment): the invites given out, the requests waiting for the owner's
    /// approval, and the credentials approved and waiting for their member to collect them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub invites: Vec<InviteRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending: Vec<PendingRequest>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outbox: Vec<OutboxEntry>,
    /// OWNER ONLY: keys whose online request the owner turned down, and when (a join from them is
    /// refused for a week rather than queued again).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub denied: Vec<(String, u64)>,
    /// OWNER ONLY: the secrets of earlier epochs (hex, epoch), newest last: the owner keeps telling
    /// members still on one that the secret moved (after a revocation).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prev_secrets: Vec<(String, u32)>,
    /// OWNER ONLY: when each earlier secret (by epoch) may go, every credential issued under it having
    /// lapsed by then (fix plan B: kept that long, at most [`MAX_PREV_SECRETS`]).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub prev_secret_retire: BTreeMap<u32, u64>,
    /// OWNER ONLY: when the secret last moved, and when it is to move again (revocations soon after a
    /// move are batched: one more move a minute after the last, F4).
    #[serde(default)]
    pub last_rotated_at: u64,
    #[serde(default)]
    pub rotate_due_at: u64,
    /// MEMBER: since when a lookup under our tag found nothing we could read (0: something read).
    #[serde(default)]
    pub nothing_since: u64,
    /// MEMBER: the epoch the owner says the secret has moved to (renew to get it), if newer than ours.
    #[serde(default)]
    pub rekey_to: u32,
    /// OWNER: what of the lists couldn't be sent to the bootstraps (too large), for the app; empty
    /// when everything fit (fix plan B).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub publish_problem: String,
    /// MEMBER: the models this swarm has listed, and the providers (member keys) that listed each:
    /// such a name stays pinned to the swarm across restarts while its providers are away (review
    /// 2 Dec), until every provider that listed it is revoked.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pinned: BTreeMap<String, BTreeSet<String>>,
    /// MEMBER: when the owner last refused a renewal (retried an hour later, not every 10 s).
    #[serde(default)]
    pub renew_refused_at: u64,
    /// MEMBER: the owner's reason for that refusal, shown in the app as a neutral line (fix plan,
    /// phase 3: not "stranded", which is only for a member too far behind to renew).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub renew_refused_reason: String,
    /// MEMBER (fix plan H, H10): since when renewals have been refused (the first refusal of a run;
    /// 0: not refused). Written when it starts, not at each refusal.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub renew_refused_since: u64,
    /// MEMBER (fix plan H, H10/H14): since when the owner's nodes haven't answered a join or a
    /// renewal (0: the last try reached one). Written when it starts and when it ends, never at each
    /// failed try.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub owner_unreachable_since: u64,
    /// MEMBER: this device's statement (fix plan G, D6), kept from its join: renewals carry it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_statement: Option<DeviceStatement>,
    /// MEMBER: keys of this device the owner didn't grant, and why ("approved to use, not to serve").
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub declined_keys: Vec<(String, String)>,
    /// Fix plan A: the swarm's locator key (hex): the tag and seal of its owner nodes' locators.
    /// The owner makes it; a member has it from its invite or from the owner's notice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locator_key: Option<String>,
    /// Fix plan I (D5, Sam 3 Dec): the swarm's recovery secret (hex): stable, in the owner's backups;
    /// members have it from the owner's notice. A restored owner publishes the root-signed control
    /// blobs under its tag, so members on a secret made after the backup still hear it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery_secret: Option<String>,
    /// OWNER, after a lost-machine restore (the locator key moved with the root): its locator-key
    /// notice goes under the recovery tag too until then (unix ms), when every credential issued
    /// before the restore has lapsed.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub recovery_locator_until: u64,
    /// Fix plan A: the owner's nodes and where each said it is (member: from locators and the
    /// invite; owner: its own nodes, for invites), by peer id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub owner_nodes: BTreeMap<String, OwnerNodeSeen>,
    /// OWNER: when the app last said it is about to invite (its invite dialog open): the node makes
    /// itself reachable for a while, so the invite can name a relay circuit (fix plan A).
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub reach_wanted_at: u64,
    /// OWNER (fix plan I, D5): the last backup made of this record (what it holds, to tell when a
    /// rotation has made it stale).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backup: Option<BackupMark>,
    /// OWNER: restored from a backup and not caught up yet: it signs nothing until it has read the
    /// swarm's newest versions from two sources at least ([`finish_restore`]). `restore_revoke`:
    /// the lost machine's own keys, revoked once it has.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub restore_pending: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub restore_revoke: Vec<String>,
    /// OWNER, restoring: who answered at the last attempt (shown while it waits).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restore_heard: Option<RestoreHeard>,
    /// OWNER (fix plan I, I5): when this record was restored from a backup (0: never). A member
    /// approved after that backup has no record here; its renewal is told so (only when its
    /// credential is this swarm's and not revoked).
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub restored_at: u64,
    /// Fix plan D (D2): the swarm's catalogue, signed by its root (the owner's own; a member's, the
    /// newest it has read). Only its names are pinned and routed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalogue: Option<openhydra_network::swarm_blob::SwarmCatalogue>,
    /// OWNER: names members advertise that the catalogue lacks (when first seen), for the owner to
    /// add or ignore; and the ones it ignored.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub proposed: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub ignored_names: BTreeSet<String>,
    /// MEMBER: when the app last asked to try reaching the owner now (its swarm page opened, or "Try
    /// now"): the enrollment back-off starts over (fix plan G).
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub retry_now_at: u64,
    /// OWNER: the statements of devices waiting or approved, by hash: their keys are approved, denied
    /// and revoked together.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub devices: BTreeMap<String, DeviceStatement>,
    /// OWNER ONLY: renew a member's credential when it asks (and isn't revoked). On by default.
    #[serde(default = "yes")]
    pub auto_renew: bool,
    /// OWNER ONLY (credentials v2): issuing keys, secrets included (this 0600 file only). New
    /// credentials are signed with the newest valid one; the key set the owner publishes lists them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub issuers: Vec<IssuerKey>,
    /// MEMBER: the owner's node (from the invite), for renewals; and a join under way.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub owner_peer_id: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub owner_addrs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub join: Option<PendingJoin>,
    pub created_at: u64,
}

fn yes() -> bool {
    true
}

/// An invite the owner gave out: its code, until when, and whether a request with it is approved
/// without asking (and with what at most).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InviteRecord {
    pub code: String,
    pub expires_at: u64,
    pub auto_approve: bool,
    pub caps: u32,
    #[serde(default)]
    pub ttl_secs: u64,
    /// Joins an invite that approves on its own lets in, at most (0: no limit), and so far.
    #[serde(default)]
    pub max_uses: u32,
    #[serde(default)]
    pub uses: u32,
    /// When it was made (owner's clock; 0 for one made before this was kept): a device statement
    /// older than this, less 5 minutes, isn't for it (fix plan G).
    #[serde(default)]
    pub created_at: u64,
}

/// An issuing key the owner holds.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IssuerKey {
    pub public_key: String,
    pub secret_key: String,
    pub not_before: u64,
    pub not_after: u64,
    /// Retired (fix plan C): signs nothing from then on; what it signed runs to its own expiry.
    #[serde(default)]
    pub retired_at: u64,
}

impl std::fmt::Debug for IssuerKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IssuerKey").field("public_key", &self.public_key).field("not_after", &self.not_after).finish_non_exhaustive()
    }
}

/// A request that came in online, waiting for the owner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingRequest {
    pub request: EnrollmentRequest,
    pub role: String,
    pub received_at: u64,
    /// The invite code it came with ("" none).
    #[serde(default)]
    pub code: String,
    /// The peer that sent it: the one its credential goes back to.
    #[serde(default)]
    pub from_peer: String,
    /// The device it came from (its statement's hash); its keys are approved or denied together.
    #[serde(default)]
    pub device: String,
    /// The invite it came with (its code's hash; "" for a request from before this was kept): when
    /// that invite expires, the request goes (fix plan J, F45).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub invite: String,
    /// Fix plan H (H7): what its invite allowed (capabilities), copied in at join, since invites
    /// are pruned when they expire: approving it by hand grants no more. None: a request saved
    /// before this was kept (its invite is looked up while the owner still holds it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invite_caps: Option<u32>,
}

/// A credential approved and waiting for its member to collect it (kept a day).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutboxEntry {
    pub credential: MembershipCredential,
    pub approved_at: u64,
    /// The peer that asked for it (its own key's peer may collect it too).
    #[serde(default)]
    pub requested_by: String,
}

/// A member's join under way: the invite's code and the signed requests to send.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingJoin {
    pub requests: Vec<EnrollmentRequest>,
    pub roles: Vec<String>,
    /// Before device statements: the raw code (no longer sent).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub code: String,
    /// The device's keys bound together, signed once at join (fix plan G, D6).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statement: Option<DeviceStatement>,
    /// Keys the owner said no to, with why (the device was approved for the rest).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub declined: Vec<(String, String)>,
    /// When its invite expires (0: not known): past it, this device says so itself (the owner's
    /// answer is the one "not approved", fix plan J).
    #[serde(default)]
    pub invite_expires_at: u64,
    pub started_at: u64,
    #[serde(default)]
    pub last_message: String,
}

/// Without the group key, the swarm secret, issuing keys or invite codes (review 2 Dec: the derived
/// `Debug` printed them all).
impl std::fmt::Debug for SwarmRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwarmRecord")
            .field("swarm_public_key", &self.swarm_public_key)
            .field("label", &self.label)
            .field("role", &self.role)
            .field("members", &self.members.len())
            .field("secret_epoch", &self.secret_epoch)
            .finish_non_exhaustive()
    }
}

fn is_empty_chain(c: &KeyChain) -> bool {
    c.sets.is_empty()
}
fn is_empty_revocations(r: &RevocationState) -> bool {
    r.is_empty()
}

impl SwarmRecord {
    fn new(swarm_public_key: String, label: String, role: SwarmRole, now_ms: u64) -> SwarmRecord {
        SwarmRecord {
            schema_version: SWARM_RECORD_SCHEMA,
            swarm_public_key,
            label,
            role,
            group_secret_key: None,
            root_secret: None,
            members: Vec::new(),
            revoked: BTreeSet::new(),
            credential: None,
            control_credential: None,
            provide_credential: None,
            swarm_secret: None,
            secret_epoch: 0,
            keychain: KeyChain::default(),
            revocations: RevocationState::default(),
            invites: Vec::new(),
            pending: Vec::new(),
            outbox: Vec::new(),
            denied: Vec::new(),
            prev_secrets: Vec::new(),
            prev_secret_retire: BTreeMap::new(),
            last_rotated_at: 0,
            rotate_due_at: 0,
            nothing_since: 0,
            publish_problem: String::new(),
            revoked_log: BTreeMap::new(),
            rekey_to: 0,
            pinned: BTreeMap::new(),
            renew_refused_at: 0,
            renew_refused_reason: String::new(),
            renew_refused_since: 0,
            owner_unreachable_since: 0,
            device_statement: None,
            declined_keys: Vec::new(),
            retry_now_at: 0,
            reach_wanted_at: 0,
            catalogue: None,
            backup: None,
            restore_pending: false,
            restore_revoke: Vec::new(),
            restore_heard: None,
            restored_at: 0,
            proposed: BTreeMap::new(),
            ignored_names: BTreeSet::new(),
            locator_key: None,
            recovery_secret: None,
            recovery_locator_until: 0,
            owner_nodes: BTreeMap::new(),
            devices: BTreeMap::new(),
            auto_renew: true,
            issuers: Vec::new(),
            owner_peer_id: String::new(),
            owner_addrs: Vec::new(),
            join: None,
            created_at: now_ms,
        }
    }

    /// The revoked member keys this node knows: the owner's own set and the newest signed list.
    pub fn all_revoked(&self) -> BTreeSet<String> {
        let mut r: BTreeSet<String> = self.revoked.iter().map(|k| k.to_ascii_lowercase()).collect();
        r.extend(self.revocations.revoked());
        r
    }

    /// The swarm's blob tag and key, when this node holds the swarm secret.
    pub fn swarm_keys(&self) -> Option<SwarmKeys> {
        let bytes: [u8; 32] = hex::decode(self.swarm_secret.as_ref()?).ok()?.try_into().ok()?;
        Some(swarm_keys(&bytes, self.secret_epoch, &self.swarm_public_key))
    }

    /// Fix plan I (D5): the recovery tag and seal, once this record has the recovery secret.
    pub fn recovery_keys(&self) -> Option<SwarmKeys> {
        let bytes: [u8; 32] = hex::decode(self.recovery_secret.as_ref()?).ok()?.try_into().ok()?;
        Some(openhydra_network::swarm_blob::recovery_keys(&bytes, &self.swarm_public_key))
    }

    /// The Provide credential this node can serve the swarm with: the dedicated slot, else a
    /// consume credential that also grants Provide (one key for both, as a headless node has).
    pub fn provide_capable_credential(&self) -> Option<&MembershipCredential> {
        self.provide_credential
            .as_ref()
            .filter(|c| c.has_capability(CAP_PROVIDE))
            .or_else(|| self.credential.as_ref().filter(|c| c.has_capability(CAP_PROVIDE)))
    }
}

fn default_record_schema() -> u32 {
    SWARM_RECORD_SCHEMA
}

/// A member entry as shown in the UI (never carries a secret).
#[derive(Debug, Clone, Serialize)]
pub struct MemberView {
    pub member_public_key: String,
    pub fingerprint: String,
    pub member_openhydra_peer_id: String,
    pub label: String,
    pub issued_at: u64,
    pub expires_at: u64,
    /// When it was revoked (in `revoked_members` only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revoked_at: Option<u64>,
    /// Every key of the device (one row per device, fix plan G).
    pub keys: Vec<String>,
    /// Whether its pass renews by itself (false: a guest, until the pass expires).
    pub renewable: bool,
    /// Fix plan H (H6): the code to check with the member: its device's code (a hash of all its
    /// keys, the same the joiner sees), or, for a member with no device statement (approved from a
    /// pasted request, or from before devices), its key's fingerprint.
    pub device_code: String,
    /// Fix plan H (H18): the limits on what it may use: teams and models (empty: none).
    pub teams: Vec<String>,
    pub models: Vec<String>,
    /// What its keys were granted together: "member" (use and serve), "consume" (use only),
    /// "provide" (serve only), "" (neither: rig control only, or a record from before grants were
    /// kept).
    pub grant: String,
    /// Fix plan H (H17): when the device first asked to be renewed while automatic renewal was off
    /// (none: it hasn't, or it was renewed since); the owner renews it with `allow_renewal`.
    pub renew_asked_at: Option<u64>,
    /// The owner has renewed it by hand: its next renewal goes through.
    pub renew_allowed: bool,
}

/// A redacted swarm view for the desktop — **guaranteed free of the group secret**. `list_swarms`
/// only ever returns these, so the private key physically cannot reach the frontend.
#[derive(Debug, Clone, Serialize)]
pub struct SwarmView {
    pub swarm_public_key: String,
    /// Short human-verifiable fingerprint of the group public key (out-of-band confirmation).
    pub fingerprint: String,
    pub label: String,
    pub role: SwarmRole,
    /// OWNER: approved members (not revoked).
    pub members: Vec<MemberView>,
    /// OWNER: members revoked since (their records kept, marked).
    pub revoked_members: Vec<MemberView>,
    /// OWNER (fix plan F, O2): members approved by an OpenHydra from before private swarms v2. Their
    /// credentials aren't accepted any more: they update and join again with a new invite.
    pub needs_update: Vec<MemberView>,
    pub member_count: usize,
    pub revoked_count: usize,
    /// MEMBER: when our credential expires (ms), if we hold one.
    pub credential_expires_at: Option<u64>,
    /// MEMBER (M5): true iff this device holds a control-capable credential for the swarm — i.e. it
    /// can send remote scope-set commands to this swarm owner's rigs. Derived from `control_credential`
    /// (dedicated control identity), falling back to a legacy dual-cap `credential` that still carries
    /// `CAP_CONTROL`. Owners read `false` here.
    pub member_can_control: bool,
    /// MEMBER (M5): when our control credential expires (ms), if we hold one. `None` for serve-only
    /// members. Lets the UI show the control grant's lifetime distinctly from the serve credential.
    pub control_credential_expires_at: Option<u64>,
    /// OWNER: requests that came in online, waiting for approval.
    pub pending: Vec<PendingView>,
    /// MEMBER: a join waiting for the owner (and the owner's last word on it).
    pub joining: Option<String>,
    /// MEMBER: whether this node serves the swarm (holds a Provide credential).
    pub member_can_provide: bool,
    /// MEMBER (fix plan B): this node can't catch up: the secret moved on more than
    /// [`MAX_PREV_SECRETS`] times, further than the owner keeps old ones, so it can't renew. Re-join
    /// with a new invite. Fewer behind, it renews (quietly retrying while the owner is away).
    pub stranded: bool,
    /// OWNER (fix plan B): what of the swarm's lists couldn't be sent to the bootstraps.
    pub publish_problem: Option<String>,
    /// MEMBER: the owner declined to renew this device's credential, and why (asked again hourly).
    pub renew_declined: Option<String>,
    /// Fix plan D: the swarm's catalogue (the names it routes), and its version.
    pub catalogue: Vec<openhydra_network::swarm_blob::CatalogueEntry>,
    pub catalogue_version: u64,
    /// OWNER: names members advertise that the catalogue lacks (not ignored), to add or ignore.
    pub proposed_models: Vec<String>,
    /// OWNER (fix plan I): when it was last backed up (none: never), whether that backup is stale (a
    /// rotation since), and whether it is being restored now.
    pub backed_up_at: Option<u64>,
    pub backup_stale: bool,
    pub restoring: bool,
    /// OWNER, restoring: who answered at the last attempt.
    pub restore_heard: Option<RestoreHeard>,
    /// MEMBER: what the owner granted, when not everything asked ("approved to use, not to serve").
    pub grant_note: Option<String>,
    /// MEMBER (fix plan H, H6): this device's code, from its own keys, to read out to the owner;
    /// none for a member that joined by a pasted request (no device statement).
    pub device_code: Option<String>,
    /// MEMBER (fix plan H, H10): since when renewals have been refused (the reason is in
    /// `renew_declined`); none while they aren't.
    pub renew_failing_since: Option<u64>,
    /// MEMBER (H10/H14): since when the owner's computer hasn't answered a join or a renewal; none
    /// once one answered.
    pub owner_unreachable_since: Option<u64>,
    /// MEMBER (H10): how many steps behind the group's secret this device is (1 to 16: it catches up
    /// by renewing); none when current, and when further behind (`stranded`).
    pub secret_behind: Option<u32>,
    /// MEMBER (H10): since when lookups of the group have found nothing this device can read; none
    /// while they work.
    pub lookup_failing_since: Option<u64>,
    /// MEMBER (fix plan I, I5): the owner's group was restored from a backup made before this
    /// device joined: it needs a new invite.
    pub joined_after_backup: bool,
    /// OWNER (fix plan H, H17): whether members' passes are renewed when they ask; none for a member.
    pub auto_renew: Option<bool>,
    /// MEMBER (review 8 Dec, #12): the join can't go on by itself (the owner refused it, its invite
    /// expired, or it was made by an older OpenHydra): a new invite is needed. False while it asks.
    pub join_ended: bool,
    /// Fix plan H (H2): the models this computer's provider advertises to this group now (each
    /// advert lasts 10 minutes). Filled in by the app from its provider's status; empty when nothing
    /// is advertised or the provider isn't running.
    pub advertised: Vec<String>,
    pub created_at: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PendingView {
    pub member_public_key: String,
    pub fingerprint: String,
    pub label: String,
    /// What the device asks for: its keys' roles, joined ("consume + provide").
    pub role: String,
    pub received_at: u64,
    /// Every key of the device waiting (one row per device, fix plan G).
    pub keys: Vec<String>,
    /// Fix plan H (H6): the device's code to check with the joiner (its statement's keys), or the
    /// key's fingerprint for a request without a device.
    pub device_code: String,
    /// Fix plan H (H7): what its invite allows: "member" (use and serve), "consume" (use only) or
    /// "provide" (serve only); none when not known (a request from before invites were kept).
    pub invite_allows: Option<String>,
    /// What approving it grants (without a narrower choice): "member", "consume", "provide", or ""
    /// (nothing: its invite allows none of what it asks).
    pub grants: String,
    /// Third review (M2): the device is in the group already: "guest" or "member"; none if not.
    pub existing: Option<String>,
}

impl MemberView {
    fn of(m: &MemberRecord, devices: &BTreeMap<String, DeviceStatement>) -> Self {
        MemberView {
            member_public_key: m.member_public_key.clone(),
            fingerprint: key_fingerprint(&m.member_public_key),
            member_openhydra_peer_id: m.member_openhydra_peer_id.clone(),
            label: m.label.clone(),
            issued_at: m.issued_at,
            expires_at: m.expires_at,
            revoked_at: (m.revoked_at != 0).then_some(m.revoked_at),
            keys: vec![m.member_public_key.clone()],
            renewable: m.renewable,
            device_code: code_of(devices, &m.device, &m.member_public_key),
            teams: m.claims.teams.clone(),
            models: m.claims.models.clone(),
            grant: grant_name(m.caps).to_string(),
            renew_asked_at: (m.renew_asked_at != 0).then_some(m.renew_asked_at),
            renew_allowed: m.renew_once,
        }
    }
}

/// Fix plan H (H6): the code of the device `device` (its statement's hash) as the owner holds it,
/// else the fingerprint of `key` (no device statement).
fn code_of(devices: &BTreeMap<String, DeviceStatement>, device: &str, key: &str) -> String {
    devices.get(device).filter(|_| !device.is_empty()).map(|st| st.code()).unwrap_or_else(|| key_fingerprint(key))
}

/// Third review (M2): whether any of `keys` is in the owner's record already: "guest" (its pass isn't
/// renewed), "member", or none.
pub fn existing_of(rec: &SwarmRecord, keys: &[String]) -> Option<&'static str> {
    let found: Vec<&MemberRecord> = rec.members.iter().filter(|m| m.is_active() && keys.iter().any(|k| k.eq_ignore_ascii_case(&m.member_public_key))).collect();
    if found.is_empty() {
        None
    } else if found.iter().any(|m| !m.renewable) {
        Some("guest")
    } else {
        Some("member")
    }
}

/// [`existing_of`] for the group `swarm_public_key` on this computer (none when it isn't here, or
/// this computer isn't its owner).
pub fn existing_in(dir: &Path, swarm_public_key: &str, keys: &[String]) -> Option<&'static str> {
    read_swarm(dir, swarm_public_key).ok().flatten().filter(|r| r.role == SwarmRole::Owner).and_then(|r| existing_of(&r, keys))
}

/// What capabilities read as for the app: "member" (use and serve), "consume" (use only),
/// "provide" (serve only), "" (neither).
pub fn grant_name(caps: u32) -> &'static str {
    match (caps & CAP_SERVE != 0, caps & CAP_PROVIDE != 0) {
        (true, true) => "member",
        (true, false) => "consume",
        (false, true) => "provide",
        (false, false) => "",
    }
}

/// Member records, one row per device (a record approved on its own is a device of one). The
/// limits shown are the ones on the device's key that uses the swarm.
fn by_device<'a>(members: impl Iterator<Item = &'a MemberRecord>, devices: &BTreeMap<String, DeviceStatement>) -> Vec<MemberView> {
    let mut out: Vec<MemberView> = Vec::new();
    let mut at: BTreeMap<String, usize> = BTreeMap::new();
    for m in members {
        match at.get(&m.device).filter(|_| !m.device.is_empty()) {
            Some(&i) => {
                out[i].keys.push(m.member_public_key.clone());
                out[i].expires_at = out[i].expires_at.max(m.expires_at);
                let caps = m.caps | match out[i].grant.as_str() {
                    "member" => CAP_SERVE | CAP_PROVIDE,
                    "consume" => CAP_SERVE,
                    "provide" => CAP_PROVIDE,
                    _ => 0,
                };
                out[i].grant = grant_name(caps).to_string();
                if m.renew_asked_at != 0 {
                    out[i].renew_asked_at = Some(out[i].renew_asked_at.map_or(m.renew_asked_at, |a| a.min(m.renew_asked_at)));
                }
                out[i].renew_allowed |= m.renew_once;
                if m.caps & CAP_SERVE != 0 {
                    out[i].teams = m.claims.teams.clone();
                    out[i].models = m.claims.models.clone();
                }
            }
            None => {
                if !m.device.is_empty() {
                    at.insert(m.device.clone(), out.len());
                }
                out.push(MemberView::of(m, devices));
            }
        }
    }
    out
}

impl SwarmRecord {
    /// What a backup made at `at_ms` of this record holds.
    fn backup_mark(&self, at_ms: u64) -> BackupMark {
        BackupMark {
            at_ms,
            secret_epoch: self.secret_epoch,
            root: self.keychain.view().map(|v| v.current_root).unwrap_or_else(|| self.swarm_public_key.clone()),
            keyset_version: self.keychain.sets.last().map_or(0, |s| s.version),
        }
    }

    /// Requests waiting, one row per device: as of now (fix plan J: a request expired, or whose
    /// invite has, isn't shown).
    fn pending_by_device(&self) -> Vec<PendingView> {
        let mut live = self.clone();
        prune_pending(&mut live, now_unix_ms());
        let mut out: Vec<PendingView> = Vec::new();
        let mut at: BTreeMap<String, usize> = BTreeMap::new();
        for p in &live.pending {
            match at.get(&p.device).filter(|_| !p.device.is_empty()) {
                Some(&i) => {
                    out[i].keys.push(p.request.member_public_key.clone());
                    out[i].role = format!("{} + {}", out[i].role, p.role);
                }
                None => {
                    if !p.device.is_empty() {
                        at.insert(p.device.clone(), out.len());
                    }
                    let cap = invite_cap(&live, p);
                    let grants = pending_device_grants(&live, p, None).iter().fold(0, |a, (_, k)| a | k);
                    out.push(PendingView {
                        member_public_key: p.request.member_public_key.clone(),
                        fingerprint: key_fingerprint(&p.request.member_public_key),
                        label: p.request.label.clone(),
                        role: p.role.clone(),
                        received_at: p.received_at,
                        keys: vec![p.request.member_public_key.clone()],
                        device_code: code_of(&live.devices, &p.device, &p.request.member_public_key),
                        invite_allows: (cap != u32::MAX).then(|| grant_name(cap & DEFAULT_MEMBER_CAPS).to_string()),
                        grants: grant_name(grants).to_string(),
                        existing: existing_of(&live, &device_keys(&live, &p.request.member_public_key)).map(String::from),
                    });
                }
            }
        }
        out
    }

    /// MEMBER: "approved to use, not to serve" when the owner granted the device's consumer key and
    /// declined its provider key (fix plan G); the owner's words otherwise.
    fn grant_note(&self) -> Option<String> {
        if self.role != SwarmRole::Member || self.declined_keys.is_empty() {
            return None;
        }
        if self.credential.is_some() && self.provide_capable_credential().is_none() {
            return Some("approved to use, not to serve".into());
        }
        self.declined_keys.first().map(|(_, why)| format!("partly approved: {why}"))
    }

    /// A member that can't catch up (see [`SwarmView::stranded`]): told the secret moved on more
    /// than [`MAX_PREV_SECRETS`] times, past the oldest the owner keeps, so renewing can't bring it
    /// back. Only that (Sam, 2 Dec 2026): 1 to 16 behind, it renews, and an owner that is offline, or
    /// refuses for now, means retrying quietly, whatever its adverts do meanwhile.
    pub fn is_stranded(&self) -> bool {
        self.role == SwarmRole::Member && self.join.is_none() && self.rekey_to > self.secret_epoch.saturating_add(MAX_PREV_SECRETS as u32)
    }

    /// The control-capable credential this record can act on, if any: the dedicated `control_credential`
    /// first, else a legacy dual-cap `credential` that still grants `CAP_CONTROL` (the transitional
    /// fallback of Inc D — keeps a pre-dedicated-identity setup working while emitting no churn once a
    /// real control credential is enrolled).
    fn control_capable_credential(&self) -> Option<&MembershipCredential> {
        self.control_credential
            .as_ref()
            .filter(|c| c.has_capability(CAP_CONTROL))
            .or_else(|| self.credential.as_ref().filter(|c| c.has_capability(CAP_CONTROL)))
    }

    /// Redact to a UI-safe view (drops `group_secret_key` and never reintroduces it).
    pub fn to_view(&self) -> SwarmView {
        let control_cred = self.control_capable_credential();
        SwarmView {
            swarm_public_key: self.swarm_public_key.clone(),
            fingerprint: key_fingerprint(&self.swarm_public_key),
            label: self.label.clone(),
            role: self.role,
            members: by_device(self.members.iter().filter(|m| m.is_active()), &self.devices),
            revoked_members: by_device(self.members.iter().filter(|m| !m.is_active()), &self.devices),
            needs_update: if self.role == SwarmRole::Owner {
                by_device(self.members.iter().filter(|m| m.is_active() && m.caps == 0 && m.device.is_empty()), &self.devices)
            } else {
                Vec::new()
            },
            member_count: by_device(self.members.iter().filter(|m| m.is_active()), &self.devices).len(),
            revoked_count: self.revoked.len(),
            credential_expires_at: self.credential.as_ref().map(|c| c.expires_at),
            member_can_control: control_cred.is_some(),
            control_credential_expires_at: control_cred.map(|c| c.expires_at),
            pending: self.pending_by_device(),
            joining: self.join.as_ref().map(|j| if j.last_message.is_empty() { "waiting for the owner".to_string() } else { j.last_message.clone() }),
            member_can_provide: self.provide_capable_credential().is_some(),
            stranded: self.is_stranded(),
            publish_problem: (self.role == SwarmRole::Owner && !self.publish_problem.is_empty()).then(|| self.publish_problem.clone()),
            grant_note: self.grant_note(),
            backed_up_at: self.backup.as_ref().map(|b| b.at_ms),
            backup_stale: self.role == SwarmRole::Owner && self.backup.as_ref().is_some_and(|b| *b != self.backup_mark(b.at_ms)),
            restoring: self.restore_pending,
            restore_heard: self.restore_pending.then(|| self.restore_heard.clone()).flatten(),
            catalogue: self.catalogue.as_ref().map(|c| c.entries.clone()).unwrap_or_default(),
            catalogue_version: self.catalogue.as_ref().map_or(0, |c| c.version),
            proposed_models: if self.role == SwarmRole::Owner {
                self.proposed.keys().filter(|n| !self.ignored_names.contains(*n) && self.catalogue.as_ref().is_none_or(|c| c.entry(n).is_none())).cloned().collect()
            } else {
                Vec::new()
            },
            renew_declined: (self.role == SwarmRole::Member && self.renew_refused_at != 0).then(|| {
                if self.renew_refused_reason.is_empty() { "no reason given".to_string() } else { self.renew_refused_reason.clone() }
            }),
            device_code: (self.role == SwarmRole::Member)
                .then(|| self.join.as_ref().and_then(|j| j.statement.as_ref()).or(self.device_statement.as_ref()).map(|st| st.code()))
                .flatten(),
            renew_failing_since: (self.role == SwarmRole::Member && self.renew_refused_at != 0)
                .then_some(if self.renew_refused_since != 0 { self.renew_refused_since } else { self.renew_refused_at }),
            owner_unreachable_since: (self.role == SwarmRole::Member && self.owner_unreachable_since != 0).then_some(self.owner_unreachable_since),
            secret_behind: (self.role == SwarmRole::Member && self.join.is_none() && self.rekey_to > self.secret_epoch && !self.is_stranded())
                .then(|| self.rekey_to - self.secret_epoch),
            lookup_failing_since: (self.role == SwarmRole::Member && self.nothing_since != 0).then_some(self.nothing_since),
            joined_after_backup: self.role == SwarmRole::Member && self.renew_refused_at != 0 && self.renew_refused_reason == JOINED_AFTER_BACKUP,
            auto_renew: (self.role == SwarmRole::Owner).then_some(self.auto_renew),
            join_ended: self.join.as_ref().is_some_and(|j| join_message_ends(&j.last_message)),
            advertised: Vec::new(),
            created_at: self.created_at,
        }
    }
}

/// Fix plan H (H2): fill each view's `advertised` from the provider's status `swarms` block
/// (`advertised`: by swarm, `{models, at_ms}`), counting only adverts younger than 10 minutes at
/// `now_ms`. No status (the provider isn't running): every list stays empty.
pub fn apply_advertised(views: &mut [SwarmView], provider_swarms: Option<&serde_json::Value>, now_ms: u64) {
    for v in views.iter_mut() {
        v.advertised = provider_swarms
            .and_then(|s| s.get("advertised"))
            .and_then(|a| a.get(&v.swarm_public_key))
            .filter(|a| a["at_ms"].as_u64().is_some_and(|at| at.saturating_add(openhydra_network::swarm_blob::ADVERT_MAX_AGE_MS) > now_ms))
            .and_then(|a| a["models"].as_array())
            .map(|m| m.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default();
    }
}

// ── persistence: one file per swarm, keyed by group public key ──

/// A 64-hex group public key is a safe filename; reject anything else so a crafted `swarm_public_key`
/// can't escape the swarms directory (path traversal). Also the shape check for a real Ed25519 pubkey.
fn is_valid_swarm_key(pk: &str) -> bool {
    pk.len() == 64 && pk.bytes().all(|b| b.is_ascii_hexdigit())
}

fn swarm_file_path(dir: &Path, swarm_public_key: &str) -> Result<PathBuf, String> {
    if !is_valid_swarm_key(swarm_public_key) {
        return Err(format!("invalid swarm public key: {swarm_public_key:?}"));
    }
    Ok(dir.join(format!("{swarm_public_key}.json")))
}

/// Read one swarm record by public key. `Ok(None)` if the file is absent.
pub fn read_swarm(dir: &Path, swarm_public_key: &str) -> Result<Option<SwarmRecord>, String> {
    let path = swarm_file_path(dir, swarm_public_key)?;
    match std::fs::read_to_string(&path) {
        Ok(s) => parse_swarm_text(&path, &s).map(Some),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("read swarm file: {e}")),
    }
}

/// What this build writes into every swarm file ([`SWARM_FORMAT_KEY`]): a file without it was
/// written last by an older build (0.3.25), which drops every field it doesn't know.
const SWARM_FORMAT: u64 = 2;
const SWARM_FORMAT_KEY: &str = "format";

/// The sibling of a swarm file (fix plan F, O6): the record as this build last wrote it, under a
/// name an older build doesn't read (`<swarm>.swarm2`, not `.json`).
fn sibling_path(path: &Path) -> PathBuf {
    path.with_extension("swarm2")
}

/// A swarm file's record. When an older build rewrote it (no [`SWARM_FORMAT_KEY`]), the fields it
/// dropped come back from the sibling: it couldn't have changed fields it doesn't know, and the ones
/// it does know (its members, its revocations) are taken from the file as it left them.
fn parse_swarm_text(path: &Path, text: &str) -> Result<SwarmRecord, String> {
    let mut v: serde_json::Value = serde_json::from_str(crate::bom::strip(text)).map_err(|e| format!("parse swarm file: {e}"))?;
    let rewritten = v.get(SWARM_FORMAT_KEY).and_then(|f| f.as_u64()).is_none_or(|f| f < SWARM_FORMAT);
    if rewritten {
        if let Some(serde_json::Value::Object(sib)) = std::fs::read_to_string(sibling_path(path)).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()) {
            if let serde_json::Value::Object(obj) = &mut v {
                for (k, val) in sib {
                    obj.entry(k).or_insert(val);
                }
            }
        }
    }
    serde_json::from_value(v).map_err(|e| format!("parse swarm file: {e}"))
}

/// A swarm file's record, or none (unreadable or malformed: skipped).
pub(crate) fn parse_swarm_file(path: &Path) -> Option<SwarmRecord> {
    std::fs::read_to_string(path).ok().and_then(|t| parse_swarm_text(path, &t).ok())
}

/// Load THIS node's stored **member** credential for a swarm (the one saved by `swarm accept`). Used
/// by the M5 remote-scope CLI to present a control credential. Errors if the swarm is unknown here or
/// no credential is stored (e.g. this node is the owner, or never accepted one).
pub fn member_credential_for(
    dir: &Path,
    swarm_public_key: &str,
) -> Result<MembershipCredential, String> {
    let rec = read_swarm(dir, swarm_public_key)?
        .ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    rec.credential.ok_or_else(|| {
        format!(
            "no member credential stored for swarm {swarm_public_key} \
             (are you the owner, or have you not run `swarm accept` yet?)"
        )
    })
}

/// Load THIS node's stored **control** credential for a swarm (M5 dedicated control identity). Used by
/// the remote-scope CLI to present a `CAP_CONTROL` credential. Returns the dedicated `control_credential`
/// when present; otherwise falls back to a legacy dual-cap serve `credential` that still grants
/// `CAP_CONTROL` (Inc D transitional path — reproduces the old consumer-key dial, but keeps a
/// pre-dedicated-identity setup working). Errors if the swarm is unknown here or this node holds no
/// control-capable credential for it.
pub fn control_credential_for(
    dir: &Path,
    swarm_public_key: &str,
) -> Result<MembershipCredential, String> {
    let rec = read_swarm(dir, swarm_public_key)?
        .ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    rec.control_capable_credential().cloned().ok_or_else(|| {
        format!(
            "no control credential stored for swarm {swarm_public_key} \
             (enroll a control device: the owner runs `swarm approve --grant control`)"
        )
    })
}

/// Pick the identity to **dial as** for a remote-scope command: the candidate identity file whose
/// public key the swarm's control credential is bound to. On the clean path this is the dedicated
/// control key; on the Inc-D fallback (a legacy dual-cap credential) it is the consumer key the
/// credential was minted against. Candidate files that don't exist are skipped and never created, so
/// probing for the control key can't spuriously generate one. Errors if no control credential is held
/// or no present candidate matches its bound key. This is what keeps the one-shot control node off the
/// gateway's PeerId (review finding B6): dialing as the credential's own bound key.
pub fn control_identity_for(
    dir: &Path,
    swarm_public_key: &str,
    candidate_identity_paths: &[PathBuf],
) -> Result<PathBuf, String> {
    let cred = control_credential_for(dir, swarm_public_key)?;
    let bound = &cred.member_public_key;
    for path in candidate_identity_paths {
        if !path.exists() {
            continue;
        }
        let id = Identity::load_or_create(path)
            .map_err(|e| format!("load identity {}: {e}", path.display()))?;
        let pk = keypair_public_hex(&id.keypair).map_err(|e| e.to_string())?;
        if &pk == bound {
            return Ok(path.clone());
        }
    }
    Err(format!(
        "no local identity matches the control credential for swarm {swarm_public_key} \
         (bound to {bound}) — enroll a control device"
    ))
}

/// Atomically write a swarm record (temp + rename). Owner files carry the group secret, so on Unix the
/// temp file is created with `0600` **before any bytes are written** (review #1: the old write-then-
/// chmod left a window where `<pk>.json.tmp` existed world-readable and a local user could race it to
/// read the group key). A stale temp from a crashed prior write is cleared first so `create_new`
/// succeeds.
pub(crate) fn write_swarm(dir: &Path, record: &SwarmRecord) -> Result<(), String> {
    let path = swarm_file_path(dir, &record.swarm_public_key)?;
    std::fs::create_dir_all(dir).map_err(|e| format!("create swarms dir: {e}"))?;
    let mut v = serde_json::to_value(record).map_err(|e| format!("encode swarm record: {e}"))?;
    if let serde_json::Value::Object(obj) = &mut v {
        obj.insert(SWARM_FORMAT_KEY.into(), SWARM_FORMAT.into());
    }
    let json = serde_json::to_string_pretty(&v).map_err(|e| format!("encode swarm record: {e}"))?;
    // The sibling first (fix plan F, O6): what an older build rewriting the file would drop.
    write_private_file(&sibling_path(&path), &json)?;
    write_private_file(&path, &json)
}

/// Write `contents` to `path` atomically, private to this user from creation.
fn write_private_file(path: &Path, contents: &str) -> Result<(), String> {
    use std::io::Write;
    let json = contents;
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let _ = std::fs::remove_file(&tmp); // clear a stale temp so create_new can't collide
    let path = path.to_path_buf();

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600); // private from creation — the secret is never on disk at wider perms
    }
    let mut f = opts.open(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
    f.write_all(json.as_bytes()).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    f.sync_all().map_err(|e| format!("sync {}: {e}", tmp.display()))?;
    drop(f);
    std::fs::rename(&tmp, &path).map_err(|e| format!("rename into {}: {e}", path.display()))?;
    // Unix: 0600 from creation (above). Windows: this user's access only (fix plan I, D10).
    #[cfg(windows)]
    crate::file_access::restrict_to_user(&path)?;
    Ok(())
}

/// A lock on the swarms folder across processes (2 Dec 2026): the app, the provider and the gateway
/// each read a swarm record, change it and write it back; without this, a stale write from one could
/// undo another's change, a revocation included. The OS's file lock (`File::try_lock`, fix plan I,
/// D9) on `.swarms.lock`, a file never deleted, taken within [`LOCK_WAIT`]: the OS lets it go when the
/// process ends, however it ends, so there is nothing stale to take over.
pub struct SwarmsLock {
    _file: std::fs::File,
}

const LOCK_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

impl SwarmsLock {
    pub fn acquire(dir: &Path) -> Result<SwarmsLock, String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create swarms dir: {e}"))?;
        let path = dir.join(".swarms.lock");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .map_err(|e| format!("open the swarms folder's lock {}: {e}", path.display()))?;
        let start = std::time::Instant::now();
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(SwarmsLock { _file: file }),
                Err(std::fs::TryLockError::WouldBlock) => {
                    if start.elapsed() > LOCK_WAIT {
                        return Err("the swarms folder is busy (another OpenHydra process holds it); try again".into());
                    }
                    std::thread::sleep(std::time::Duration::from_millis(15));
                }
                Err(std::fs::TryLockError::Error(e)) => {
                    return Err(format!(
                        "the swarms folder {} can't be locked ({e}): its file system doesn't support file locks; keep it on a local disk",
                        dir.display()
                    ))
                }
            }
        }
    }
}

/// Every swarm record on disk, as UI-safe views (no secrets). Best-effort: an unreadable/corrupt file
/// is skipped, not fatal.
pub fn list_swarms(dir: &Path) -> Result<Vec<SwarmView>, String> {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("read swarms dir: {e}")),
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if let Ok(s) = std::fs::read_to_string(&path) {
            if let Ok(rec) = parse_swarm_text(&path, &s) {
                out.push(rec.to_view());
            }
        }
    }
    out.sort_by(|a, b| a.created_at.cmp(&b.created_at));
    Ok(out)
}

/// A private group this computer shares with another one (the Network view's "Groups in common").
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GroupInCommon {
    pub label: String,
    pub fingerprint: String,
    /// What the other computer is in it: `member` (of a group this computer owns) or `owner` (of a
    /// group this computer belongs to).
    pub their_role: &'static str,
}

/// The private groups this computer shares with the node `libp2p_peer_id`, as far as its own
/// records say: the groups it owns in which one of that node's keys is an approved member, and the
/// groups it belongs to whose owner runs that node. Fellow members of someone else's group aren't
/// known to a member, so they aren't found.
pub fn groups_with_peer(dir: &Path, libp2p_peer_id: &str) -> Result<Vec<GroupInCommon>, String> {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("read swarms dir: {e}")),
    };
    let peer = libp2p_peer_id.trim();
    let is_peer = |key_hex: &str| openhydra_network::membership::peer_id_of_public_key_hex(key_hex).is_ok_and(|p| p.to_base58() == peer);
    let now = now_unix_ms();
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Some(rec) = std::fs::read_to_string(&path).ok().and_then(|s| parse_swarm_text(&path, &s).ok()) else { continue };
        let their_role = match rec.role {
            SwarmRole::Owner if rec.members.iter().any(|m| m.revoked_at == 0 && now < m.expires_at && is_peer(&m.member_public_key)) => "member",
            SwarmRole::Member if rec.owner_peer_id == peer || rec.owner_nodes.get(peer).is_some_and(|n| now < n.expires_at) => "owner",
            _ => continue,
        };
        out.push((rec.created_at, GroupInCommon { label: rec.label.clone(), fingerprint: key_fingerprint(&rec.swarm_public_key), their_role }));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out.into_iter().map(|(_, g)| g).collect())
}

// ── owner operations ──

/// Create a new swarm: generate a group keypair, persist an OWNER record (0600), return its view.
pub fn create_swarm(dir: &Path, label: &str, now_ms: u64) -> Result<SwarmView, String> {
    // The same rule as a rename: a name of up to 64 characters on one line.
    let label = checked_swarm_label(label)?;
    let (public, secret) = generate_group_keypair_hex().map_err(|e| e.to_string())?;
    let mut record = SwarmRecord::new(public, label.to_string(), SwarmRole::Owner, now_ms);
    record.group_secret_key = Some(secret);
    ensure_swarm_secret(&mut record);
    record.recovery_secret = Some(hex::encode(openhydra_network::swarm_blob::generate_swarm_secret()));
    write_swarm(dir, &record)?;
    Ok(record.to_view())
}

/// Owner approves an enrollment request into a signed credential. Verifies the request (proving the
/// member holds `member_public_key`), signs a credential with the group key valid for `ttl_secs`,
/// records the member, and persists. Returns `(credential, magnet)` — the owner sends either back to
/// the member out-of-band. Refuses if the request names a *different* swarm, or the member is revoked.
/// Owner approves a member with the default (serve-only) capability — the common case. See
/// [`approve_member_with_caps`] to also grant [`CAP_CONTROL`] (an M5 rig-control device).
pub fn approve_member(
    dir: &Path,
    swarm_public_key: &str,
    request_str: &str,
    member_label: &str,
    ttl_secs: u64,
    now_ms: u64,
) -> Result<ApprovedCredential, String> {
    approve_member_with_caps(dir, swarm_public_key, request_str, member_label, ttl_secs, DEFAULT_MEMBER_CAPS, now_ms)
}

/// What a member gets by default (decision D1, 11 Nov): use the swarm's models and serve its own to
/// the swarm. The owner can approve with less (a per-member switch).
pub const DEFAULT_MEMBER_CAPS: u32 = CAP_SERVE | CAP_PROVIDE;

/// Give an owner record its swarm secret if it has none yet (a swarm made before v2): epoch 1.
fn ensure_swarm_secret(record: &mut SwarmRecord) -> bool {
    if record.role != SwarmRole::Owner || record.swarm_secret.is_some() {
        return false;
    }
    record.swarm_secret = Some(hex::encode(openhydra_network::swarm_blob::generate_swarm_secret()));
    record.secret_epoch = record.secret_epoch.max(1);
    true
}

/// Sign a schema-3 credential for `member_pk` in the owner's swarm `record`, with `caps`, the swarm
/// secret sealed to the member's key, and `subject_kind`.
fn issue_v3(
    record: &SwarmRecord,
    member_pk: &str,
    member_openhydra_peer_id: &str,
    caps: u32,
    subject_kind: &str,
    now_ms: u64,
    expires_at: u64,
) -> Result<MembershipCredential, String> {
    record.group_secret_key.as_ref().ok_or("owner record is missing its group key")?;
    if record.restore_pending {
        return Err(RESTORING.into());
    }
    let mut cred = MembershipCredential::new_unsigned(member_pk, member_openhydra_peer_id, &record.label, now_ms, expires_at)
        .granting(caps)
        .schema3();
    cred.subject_kind = subject_kind.to_string();
    // A Provide credential carries the swarm's lowest credential schema, for its provider to enforce.
    if caps & CAP_PROVIDE != 0 {
        let min = record.keychain.view().map_or(0, |v| v.min_credential_schema);
        if min > 1 {
            cred.min_peer_schema = min;
        }
    }
    // Control-only credentials don't carry the swarm secret (fix plan I, F43): rig control reads no
    // swarm blobs, and a control device that leaks would otherwise leak the swarm's model list.
    let reads_the_swarm = caps & !CAP_CONTROL != 0;
    if let Some(secret) = record.swarm_secret.as_ref().filter(|_| reads_the_swarm) {
        let bytes: [u8; 32] = hex::decode(secret)
            .ok()
            .and_then(|b| b.try_into().ok())
            .ok_or("owner record's swarm secret is malformed")?;
        cred.secret_epoch = record.secret_epoch;
        cred.sealed_secret = seal_secret_to_member(&bytes, record.secret_epoch, &record.swarm_public_key, member_pk)
            .map_err(|e| format!("seal the swarm secret: {e}"))?;
    }
    sign_as_owner(record, cred, now_ms)
}

/// The secret (hex) of the swarm's current root: after a rotation the successor's, else the group
/// key's. Lists, key sets, notices and (with no issuing key) credentials are signed with it.
pub fn current_root_secret(record: &SwarmRecord) -> Option<&String> {
    record.root_secret.as_ref().or(record.group_secret_key.as_ref())
}

/// Sign `cred` with the owner's newest issuing key that may sign now (credentials v2), its expiry
/// cut to the key's end (fix plan C, F5: a credential no longer outlives its issuing key); else
/// with the current root (as an issuer, after a rotation).
fn sign_as_owner(record: &SwarmRecord, mut cred: MembershipCredential, now_ms: u64) -> Result<MembershipCredential, String> {
    if record.restore_pending {
        return Err(RESTORING.into());
    }
    let issuer = record
        .issuers
        .iter()
        .filter(|k| k.not_before <= now_ms && now_ms < k.not_after && (k.retired_at == 0 || now_ms < k.retired_at))
        .max_by_key(|k| k.not_before);
    match issuer {
        Some(k) => {
            cred.expires_at = cred.expires_at.min(k.not_after);
            openhydra_network::membership::sign_credential_as_issuer_with_secret_hex(cred, &record.swarm_public_key, &k.secret_key)
                .map_err(|e| format!("sign credential: {e}"))
        }
        None => match record.root_secret.as_ref() {
            Some(root) => openhydra_network::membership::sign_credential_as_issuer_with_secret_hex(cred, &record.swarm_public_key, root)
                .map_err(|e| format!("sign credential: {e}")),
            None => {
                let group = record.group_secret_key.as_ref().ok_or("owner record is missing its group key")?;
                sign_credential_with_secret_hex(cred, group).map_err(|e| format!("sign credential: {e}"))
            }
        },
    }
}

/// Whether `cred` (held in `rec`) should be renewed now: running out, or its signer can no longer
/// be trusted, or its signer's window is near its end (fix plan C: renew before the key's end, not
/// only before the credential's).
pub fn credential_needs_renewal(rec: &SwarmRecord, cred: &MembershipCredential, now_ms: u64) -> bool {
    if !credential_is_fresh(cred, now_ms) {
        return true;
    }
    let Some(view) = rec.keychain.view() else { return false };
    let signer = if cred.issuer_key.is_empty() { cred.swarm_public_key.to_ascii_lowercase() } else { cred.issuer_key.to_ascii_lowercase() };
    if !view.trusted_now(&signer, now_ms) && !(signer == view.swarm_public_key && !view.is_revoked(&signer)) {
        return true;
    }
    let life = cred.expires_at.saturating_sub(cred.issued_at);
    view.window_end(&signer).is_some_and(|end| end.saturating_sub(now_ms) <= life / 5)
}

/// The owner changes its swarm's key set (credentials v2): adds an issuing key valid `days` from
/// now, retires one (it signs nothing more; what it signed runs to its own expiry), revokes one
/// (everything it signed is cut off), and/or sets the lowest credential schema the swarm accepts (3 =
/// only credentials v2). Only the swarm's issuing keys can be retired or revoked here (F6: retiring
/// the swarm key itself bricked the swarm). Signs the next key set (one version up) with the current
/// root; members get it through the swarm's blobs. Returns the new version.
pub fn change_keyset(
    dir: &Path,
    swarm_public_key: &str,
    add_issuer_days: Option<u64>,
    retire_issuer: Option<&str>,
    revoke_issuer: Option<&str>,
    min_schema: Option<u32>,
    now_ms: u64,
) -> Result<u64, String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner changes its key set".into());
    }
    if rec.restore_pending {
        return Err(RESTORING.into());
    }
    let root = current_root_secret(&rec).cloned().ok_or("owner record is missing its group key")?;
    let prev = rec.keychain.view();
    let mut newly_revoked: Vec<String> = Vec::new();
    for (k, revoke) in [(retire_issuer, false), (revoke_issuer, true)] {
        let Some(k) = k else { continue };
        let k = k.trim().to_ascii_lowercase();
        let Some(i) = rec.issuers.iter_mut().find(|i| i.public_key == k) else {
            return Err(format!("{k} isn't one of this swarm's issuing keys"));
        };
        if revoke {
            newly_revoked.push(k.clone());
        } else if i.retired_at == 0 {
            i.retired_at = now_ms;
        }
    }
    rec.issuers.retain(|i| !newly_revoked.contains(&i.public_key));
    if let Some(days) = add_issuer_days {
        let (public_key, secret_key) = generate_group_keypair_hex().map_err(|e| e.to_string())?;
        rec.issuers.push(IssuerKey { public_key, secret_key, not_before: now_ms, not_after: now_ms.saturating_add(days.saturating_mul(86_400_000)), retired_at: 0 });
    }
    rec.issuers.retain(|k| k.not_after > now_ms);
    let mut set = openhydra_network::keyset::KeySet::new(&rec.swarm_public_key, rec.keychain.sets.last().map_or(1, |s| s.version + 1), now_ms);
    set.keys = rec
        .issuers
        .iter()
        .map(|k| openhydra_network::keyset::IssuingKey {
            public_key: k.public_key.clone(),
            not_before: k.not_before,
            not_after: k.not_after,
            retired_at: k.retired_at,
            label: String::new(),
        })
        .collect();
    set.revoked_keys = rec.keychain.sets.last().map(|s| s.revoked_keys.clone()).unwrap_or_default();
    for k in newly_revoked {
        if !set.revoked_keys.contains(&k) {
            set.revoked_keys.push(k);
        }
    }
    set.min_credential_schema = min_schema.unwrap_or_else(|| prev.as_ref().map_or(1, |v| v.min_credential_schema));
    let signed = openhydra_network::keyset::sign_keyset_with_secret_hex(set, &root).map_err(|e| e.to_string())?;
    rec.keychain.add(&rec.swarm_public_key.clone(), &signed).map_err(|e| e.to_string())?;
    write_swarm(dir, &rec)?;
    Ok(signed.version)
}

/// Rotate the swarm's root (fix plan C): a new root key, handed over to by a key set the current root
/// signs; from then on the new root signs lists, key sets, notices and (with no issuing key)
/// credentials, and the old one is retired. The revocation list is signed again by the new root,
/// with every revoked key. Members get the hand-over through the swarm's blobs and renew; what the
/// old root signed is renewed for members in good standing. Returns the new root's public key.
pub fn rotate_root(dir: &Path, swarm_public_key: &str, now_ms: u64) -> Result<String, String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner rotates its root".into());
    }
    if rec.restore_pending {
        return Err(RESTORING.into());
    }
    let new_pub = rotate_root_in(&mut rec, now_ms)?;
    write_swarm(dir, &rec)?;
    Ok(new_pub)
}

/// [`rotate_root`] on a record in hand (the caller holds the lock and writes it).
fn rotate_root_in(rec: &mut SwarmRecord, now_ms: u64) -> Result<String, String> {
    let old_root = current_root_secret(rec).cloned().ok_or("owner record is missing its group key")?;
    let (new_pub, new_secret) = generate_group_keypair_hex().map_err(|e| e.to_string())?;
    let mut set = openhydra_network::keyset::KeySet::new(&rec.swarm_public_key, rec.keychain.sets.last().map_or(1, |s| s.version + 1), now_ms);
    if let Some(last) = rec.keychain.sets.last() {
        set.keys = last.keys.clone();
        set.revoked_keys = last.revoked_keys.clone();
        set.min_credential_schema = last.min_credential_schema;
    }
    set.successor_root = new_pub.clone();
    let signed = openhydra_network::keyset::sign_keyset_with_secret_hex(set, &old_root).map_err(|e| e.to_string())?;
    rec.keychain.add(&rec.swarm_public_key.clone(), &signed).map_err(|e| e.to_string())?;
    rec.root_secret = Some(new_secret);
    // A new locator key with a new root (fix plan A): the old one may have gone with the old root.
    rec.locator_key = Some(hex::encode(openhydra_network::swarm_blob::generate_swarm_secret()));
    // The catalogue, signed again by the new root (members take only the current root's).
    if let Some(c) = rec.catalogue.clone() {
        let c = openhydra_network::swarm_blob::SwarmCatalogue { version: c.version.saturating_add(1), issued_at_ms: now_ms, ..c };
        rec.catalogue = Some(openhydra_network::swarm_blob::sign_catalogue(c, rec.root_secret.as_deref().unwrap_or_default()).map_err(|e| e.to_string())?);
    }
    sign_owner_revocations(rec, now_ms)?;
    Ok(new_pub)
}

/// The longest name a swarm may be given (made or renamed).
pub const MAX_SWARM_LABEL_CHARS: usize = 64;

/// A swarm's name as given, trimmed, when it may be used: not empty, at most
/// [`MAX_SWARM_LABEL_CHARS`] characters, and no line breaks or control characters. The one rule
/// for making a swarm and renaming it.
pub fn checked_swarm_label(label: &str) -> Result<&str, String> {
    let label = label.trim();
    if label.is_empty() {
        return Err("give the group a name".into());
    }
    if label.chars().count() > MAX_SWARM_LABEL_CHARS {
        return Err(format!("a group's name is {MAX_SWARM_LABEL_CHARS} characters at most"));
    }
    if label.chars().any(char::is_control) {
        return Err("a group's name can't hold line breaks or control characters".into());
    }
    Ok(label)
}

/// Rename a swarm on this node. The name is this node's own label for it (an owner's is what its
/// later invites carry); nothing signed changes, and other members keep the name they have.
pub fn rename_swarm(dir: &Path, swarm_public_key: &str, label: &str) -> Result<(), String> {
    let label = checked_swarm_label(label)?;
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.label != label {
        rec.label = label.to_string();
        write_swarm(dir, &rec)?;
    }
    Ok(())
}

/// Fix plan A: a new locator key for the swarm (the owner's command; revocations don't change it).
/// Members learn it from the owner's notice under the swarm's tag; old invites stop locating.
pub fn rotate_locator_key(dir: &Path, swarm_public_key: &str) -> Result<(), String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner changes its locator key".into());
    }
    rec.locator_key = Some(hex::encode(openhydra_network::swarm_blob::generate_swarm_secret()));
    write_swarm(dir, &rec)
}

/// Fix plan A: the owner's locator key, made the first time it is needed.
pub fn ensure_locator_key(dir: &Path, swarm_public_key: &str) -> Option<[u8; 32]> {
    let parse = |k: &str| hex::decode(k).ok().and_then(|b| <[u8; 32]>::try_from(b).ok());
    let _lock = SwarmsLock::acquire(dir).ok()?;
    let mut rec = read_swarm(dir, swarm_public_key).ok()??;
    if rec.role != SwarmRole::Owner {
        return rec.locator_key.as_deref().and_then(parse);
    }
    if let Some(k) = rec.locator_key.as_deref().and_then(parse) {
        return Some(k);
    }
    let k = openhydra_network::swarm_blob::generate_swarm_secret();
    rec.locator_key = Some(hex::encode(k));
    write_swarm(dir, &rec).ok()?;
    Some(k)
}

/// Fix plan I (D5): the owner's recovery secret, made the first time it's needed (a swarm created
/// before it existed). A member's: what it has learned (none yet: none).
pub fn ensure_recovery_secret(dir: &Path, swarm_public_key: &str) -> Option<[u8; 32]> {
    let parse = |k: &str| hex::decode(k).ok().and_then(|b| <[u8; 32]>::try_from(b).ok());
    let _lock = SwarmsLock::acquire(dir).ok()?;
    let mut rec = read_swarm(dir, swarm_public_key).ok()??;
    if let Some(k) = rec.recovery_secret.as_deref().and_then(parse) {
        return Some(k);
    }
    if rec.role != SwarmRole::Owner {
        return None;
    }
    let k = openhydra_network::swarm_blob::generate_swarm_secret();
    rec.recovery_secret = Some(hex::encode(k));
    write_swarm(dir, &rec).ok()?;
    Some(k)
}

/// Fix plan I (D5): a member read the swarm's recovery secret (a notice the root signed).
pub fn note_recovery_secret(dir: &Path, swarm_public_key: &str, secret: &[u8; 32]) {
    let Ok(_lock) = SwarmsLock::acquire(dir) else { return };
    let Ok(Some(mut rec)) = read_swarm(dir, swarm_public_key) else { return };
    let hexed = hex::encode(secret);
    if rec.role == SwarmRole::Member && rec.recovery_secret.as_deref() != Some(hexed.as_str()) {
        rec.recovery_secret = Some(hexed);
        if let Err(e) = write_swarm(dir, &rec) {
            tracing::warn!(%e, "swarm record not saved");
        }
    }
}

/// Fix plan A: an owner node said where it is (a verified locator, or the owner's own node): kept
/// when newer than what this record holds for that node; expired ones dropped.
pub fn note_owner_node(dir: &Path, swarm_public_key: &str, peer_id: &str, seen: OwnerNodeSeen, now_ms: u64) {
    let Ok(_lock) = SwarmsLock::acquire(dir) else { return };
    let Ok(Some(mut rec)) = read_swarm(dir, swarm_public_key) else { return };
    let before = rec.owner_nodes.clone();
    rec.owner_nodes.retain(|_, n| now_ms < n.expires_at);
    if rec.owner_nodes.get(peer_id).is_none_or(|n| seen.seq > n.seq) && now_ms < seen.expires_at {
        rec.owner_nodes.insert(peer_id.to_string(), seen);
    }
    while rec.owner_nodes.len() > 8 {
        let oldest = rec.owner_nodes.iter().min_by_key(|(_, n)| n.seq).map(|(k, _)| k.clone()).unwrap_or_default();
        rec.owner_nodes.remove(&oldest);
    }
    if rec.owner_nodes != before {
        if let Err(e) = write_swarm(dir, &rec) {
            tracing::warn!(%e, "swarm record not saved");
        }
    }
}

/// Fix plan A: the locator key the owner's notice carries, for a member record.
pub fn note_locator_key(dir: &Path, swarm_public_key: &str, key: &[u8; 32]) {
    let Ok(_lock) = SwarmsLock::acquire(dir) else { return };
    let Ok(Some(mut rec)) = read_swarm(dir, swarm_public_key) else { return };
    let hexed = hex::encode(key);
    if rec.role == SwarmRole::Member && rec.locator_key.as_deref() != Some(hexed.as_str()) {
        rec.locator_key = Some(hexed);
        if let Err(e) = write_swarm(dir, &rec) {
            tracing::warn!(%e, "swarm record not saved");
        }
    }
}

/// Fix plan A: the owner nodes to dial, in order: the one the member was told of first (its
/// addresses and its locator's), then every other node with a fresh locator, newest first.
pub fn owner_targets(rec: &SwarmRecord, now_ms: u64) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    let fresh = |n: &OwnerNodeSeen| now_ms < n.expires_at;
    if !rec.owner_peer_id.is_empty() {
        let mut addrs = rec.owner_addrs.clone();
        if let Some(n) = rec.owner_nodes.get(&rec.owner_peer_id).filter(|n| fresh(n)) {
            for a in &n.addrs {
                if !addrs.contains(a) {
                    addrs.insert(0, a.clone());
                }
            }
        }
        out.push((rec.owner_peer_id.clone(), addrs));
    }
    let mut others: Vec<(&String, &OwnerNodeSeen)> = rec.owner_nodes.iter().filter(|(p, n)| **p != rec.owner_peer_id && fresh(n)).collect();
    others.sort_by(|a, b| b.1.seq.cmp(&a.1.seq));
    out.extend(others.into_iter().map(|(p, n)| (p.clone(), n.addrs.clone())));
    out
}

/// Owner approves an enrollment request into a signed credential granting `capabilities`
/// ([`CAP_SERVE`] and/or [`CAP_CONTROL`], M5). Verifies the request (proving the requester holds the
/// key), refuses a revoked member, records it, and persists. Returns `(credential, magnet)` — the
/// owner sends either back to the member. A `CAP_CONTROL` grant lets that member's device issue
/// `REMOTE_SCOPE_SET` commands to this owner's rigs.
pub fn approve_member_with_caps(
    dir: &Path,
    swarm_public_key: &str,
    request_str: &str,
    member_label: &str,
    ttl_secs: u64,
    capabilities: u32,
    now_ms: u64,
) -> Result<ApprovedCredential, String> {
    approve_member_with_limits(dir, swarm_public_key, request_str, member_label, ttl_secs, capabilities, None, now_ms)
}

/// [`approve_member_with_caps`] with the owner's limits on what the member may use (fix plan H,
/// H18: teams and models, on a credential that uses the swarm; none: what its record keeps).
#[allow(clippy::too_many_arguments)]
pub fn approve_member_with_limits(
    dir: &Path,
    swarm_public_key: &str,
    request_str: &str,
    member_label: &str,
    ttl_secs: u64,
    capabilities: u32,
    limits: Option<&MemberLimits>,
    now_ms: u64,
) -> Result<ApprovedCredential, String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut record = read_swarm(dir, swarm_public_key)?
        .ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    let req = parse_enrollment_request(request_str)?;
    let out = approve_request_in(&mut record, &req, swarm_public_key, member_label, ttl_secs, capabilities, limits, None, now_ms)?;
    write_swarm(dir, &record)?;
    Ok(out)
}

/// Fix plan H (H3): what a request code holds, for the owner to check before approving (a bundle
/// or a bare `openhydra:enroll:` code; nothing is approved).
#[derive(Debug, Clone, Serialize)]
pub struct RequestCodePreview {
    /// Whether it is a bundle (`openhydra:enroll-bundle:`).
    pub bundled: bool,
    pub label: String,
    /// The group it names ("" when it names none).
    pub swarm_public_key: String,
    /// The code to check with the member: for a bundle, the device code over every key in it (with or
    /// without a statement: a key swapped in transit changes it); for a bare code, its key's
    /// fingerprint.
    pub code: String,
    /// Whether its keys are bound into one device (a bundle naming the group).
    pub one_device: bool,
    /// Its roles in order ("consume", "provide", "control"; "" for a bare code, whose role isn't said).
    pub roles: Vec<String>,
    pub keys: Vec<RequestCodeKey>,
    /// Third review (M2): "guest" or "member" when one of its keys is in the group already (filled
    /// by [`preview_request_code_in`]); none otherwise.
    pub existing: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RequestCodeKey {
    pub role: String,
    pub member_public_key: String,
    pub fingerprint: String,
    pub member_openhydra_peer_id: String,
}

/// Read a request code (bundle or bare) and check every signature in it ([`RequestCodePreview`]).
pub fn preview_request_code(s: &str) -> Result<RequestCodePreview, String> {
    use openhydra_network::swarm_enroll::RequestBundle;
    if RequestBundle::is_bundle(s) {
        let b = RequestBundle::from_magnet(s).map_err(|e| e.to_string())?;
        let first = &b.requests[0].request;
        let keys: Vec<RequestCodeKey> = b
            .requests
            .iter()
            .map(|r| RequestCodeKey { role: r.role.clone(), member_public_key: r.request.member_public_key.to_ascii_lowercase(), fingerprint: key_fingerprint(&r.request.member_public_key), member_openhydra_peer_id: r.request.member_openhydra_peer_id.clone() })
            .collect();
        return Ok(RequestCodePreview {
            bundled: true,
            label: first.label.clone(),
            swarm_public_key: first.swarm_public_key.to_ascii_lowercase(),
            code: b.code(),
            one_device: b.statement.is_some(),
            roles: keys.iter().map(|k| k.role.clone()).collect(),
            keys,
            existing: None,
        });
    }
    let r = preview_enrollment_request(s)?;
    Ok(RequestCodePreview {
        bundled: false,
        label: r.label.clone(),
        swarm_public_key: r.swarm_public_key.to_ascii_lowercase(),
        code: key_fingerprint(&r.member_public_key),
        one_device: false,
        roles: vec![String::new()],
        keys: vec![RequestCodeKey { role: String::new(), member_public_key: r.member_public_key.to_ascii_lowercase(), fingerprint: key_fingerprint(&r.member_public_key), member_openhydra_peer_id: r.member_openhydra_peer_id }],
        existing: None,
    })
}

/// [`preview_request_code`], with `existing` filled from this computer's record of the group
/// `swarm_public_key` (else the group the code names, when it names one).
pub fn preview_request_code_in(dir: &Path, s: &str, swarm_public_key: Option<&str>) -> Result<RequestCodePreview, String> {
    let mut p = preview_request_code(s)?;
    let swarm = swarm_public_key.map(str::to_string).filter(|s| !s.is_empty()).unwrap_or_else(|| p.swarm_public_key.clone());
    if is_valid_swarm_key(&swarm.to_ascii_lowercase()) {
        let keys: Vec<String> = p.keys.iter().map(|k| k.member_public_key.clone()).collect();
        p.existing = existing_in(dir, &swarm.to_ascii_lowercase(), &keys).map(String::from);
    }
    Ok(p)
}

/// Whether `s` is a bundled request code (`openhydra:enroll-bundle:`).
pub fn is_request_bundle(s: &str) -> bool {
    openhydra_network::swarm_enroll::RequestBundle::is_bundle(s)
}

/// Whether `s` is a pass bundle (`openhydra:credential-bundle:`).
pub fn is_pass_bundle(s: &str) -> bool {
    openhydra_network::swarm_enroll::PassBundle::is_bundle(s)
}

/// What a key labelled `role` in a bundle may be granted at most.
pub fn role_cap(role: &str) -> u32 {
    openhydra_network::swarm_enroll::role_cap(role)
}

/// Fix plan H (H3): a bundled request code from this device's keys (`keys`: role and identity file),
/// for the swarm `swarm_hint` ("" if not named: then its keys aren't bound into one device).
/// Returns the code and the device code to read out (over every key, bound or not).
pub fn request_bundle_at(keys: &[(&str, &Path)], swarm_hint: &str, label: &str, now_ms: u64) -> Result<(String, String), String> {
    let swarm_hint = &openhydra_network::swarm_enroll::check_group_hint(swarm_hint).map_err(|_| openhydra_network::swarm_enroll::BAD_GROUP_KEY.to_string())?;
    let ids: Vec<(&str, Identity)> = keys
        .iter()
        .map(|(role, p)| Identity::load_or_create(p).map(|i| (*role, i)).map_err(|e| format!("load identity: {e}")))
        .collect::<Result<_, _>>()?;
    let refs: Vec<(&str, &_, String)> = ids.iter().map(|(r, i)| (*r, &i.keypair, i.openhydra_peer_id.clone())).collect();
    let b = openhydra_network::swarm_enroll::RequestBundle::make(swarm_hint.trim(), label, now_ms, &refs).map_err(|e| e.to_string())?;
    Ok((b.to_magnet().map_err(|e| e.to_string())?, b.code()))
}

/// Review 8 Dec (#6), third review (L2): what an online join checks, for a request code (bundled or
/// bare): any key of the device removed, or the device turned down this week: refused; made more
/// than a week ago (an invite's default life), or dated more than 5 minutes ahead: refused.
fn check_request_code(record: &SwarmRecord, keys: &[String], made_at: &[u64], now_ms: u64) -> Result<(), String> {
    use openhydra_network::swarm_enroll::STATEMENT_SKEW_MS;
    if keys.iter().any(|k| is_revoked(record, k)) {
        return Err("a key of this device was removed from the group; it can't be approved again".into());
    }
    if keys.iter().any(|k| record.denied.iter().any(|(d, at)| d.eq_ignore_ascii_case(k) && now_ms.saturating_sub(*at) < PENDING_KEEP_MS)) {
        return Err("you turned this device down this week; it can't be approved from a request code yet".into());
    }
    if made_at.iter().any(|t| now_ms.saturating_sub(*t) > REQUEST_CODE_MAX_AGE_MS) {
        return Err("this request code is too old; ask them to make a new one".into());
    }
    if made_at.iter().any(|t| *t > now_ms.saturating_add(STATEMENT_SKEW_MS)) {
        return Err("this request code is dated ahead: check that device's clock".into());
    }
    Ok(())
}

/// Third review (L4): two device codes or fingerprints are the same, whatever their spacing or case.
pub fn codes_match(a: &str, b: &str) -> bool {
    let norm = |s: &str| s.chars().filter(|c| !c.is_whitespace() && *c != '\u{a0}').flat_map(char::to_uppercase).collect::<String>();
    !norm(a).is_empty() && norm(a) == norm(b)
}

/// Third review (L2, L9): approve bare request codes (each with what its key gets) all or nothing,
/// with a bundle's checks; one write.
#[allow(clippy::too_many_arguments)]
pub fn approve_request_codes(
    dir: &Path,
    swarm_public_key: &str,
    codes: &[(String, u32)],
    member_label: &str,
    ttl_secs: u64,
    limits: Option<&MemberLimits>,
    now_ms: u64,
) -> Result<Vec<ApprovedCredential>, String> {
    let reqs: Vec<(EnrollmentRequest, u32)> = codes.iter().map(|(c, caps)| parse_enrollment_request(c).map(|r| (r, *caps))).collect::<Result<_, _>>()?;
    let _lock = SwarmsLock::acquire(dir)?;
    let mut record = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if record.role != SwarmRole::Owner {
        return Err("only the swarm owner can approve members".into());
    }
    let keys: Vec<String> = reqs.iter().map(|(r, _)| r.member_public_key.to_ascii_lowercase()).collect();
    let times: Vec<u64> = reqs.iter().map(|(r, _)| r.requested_at).collect();
    check_request_code(&record, &keys, &times, now_ms)?;
    let mut out = Vec::new();
    for (r, caps) in &reqs {
        out.push(approve_request_in(&mut record, r, swarm_public_key, member_label, ttl_secs, *caps, limits, None, now_ms)?);
    }
    write_swarm(dir, &record)?;
    Ok(out)
}

/// Review 8 Dec (#6): how long a bundled request code is good for: a week, an invite's default life
/// (a code may sit in a chat for days).
pub const REQUEST_CODE_MAX_AGE_MS: u64 = 7 * 24 * 3600 * 1000;

/// The passes an owner issued for a request bundle: each role's, and all of them as one code.
#[derive(Debug, Clone)]
pub struct BundleApproval {
    pub passes: Vec<(String, ApprovedCredential)>,
    pub bundle: String,
}

/// One code carrying `passes` (role, credential) and the swarm's key sets (fix plan H, H3).
pub fn pass_bundle(dir: &Path, swarm_public_key: &str, passes: &[(String, MembershipCredential)]) -> Result<String, String> {
    let rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    openhydra_network::swarm_enroll::PassBundle {
        version: openhydra_network::swarm_enroll::BUNDLE_VERSION,
        passes: passes.iter().map(|(role, c)| openhydra_network::swarm_enroll::RolePass { role: role.clone(), credential: c.clone() }).collect(),
        keysets: rec.keychain.sets.clone(),
    }
    .to_magnet()
    .map_err(|e| e.to_string())
}

/// Fix plan H (H3): the owner approves a bundled request code. Each key gets at most what its role
/// allows ([`openhydra_network::swarm_enroll::role_cap`]: use, serve or control), within the owner's
/// `grant` (capabilities); a key left with nothing gets no pass. A bundle that binds its keys into
/// one device (a statement made for no invite, every key signing) is recorded as one: one row, one
/// device code, approved, denied and revoked together. All in one write.
#[allow(clippy::too_many_arguments)]
pub fn approve_request_bundle(
    dir: &Path,
    swarm_public_key: &str,
    bundle: &str,
    member_label: &str,
    ttl_secs: u64,
    grant: u32,
    limits: Option<&MemberLimits>,
    now_ms: u64,
) -> Result<BundleApproval, String> {
    use openhydra_network::swarm_enroll::{role_cap, RequestBundle};
    let b = RequestBundle::from_magnet(bundle).map_err(|e| e.to_string())?;
    let _lock = SwarmsLock::acquire(dir)?;
    let mut record = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if record.role != SwarmRole::Owner {
        return Err("only the swarm owner can approve members".into());
    }
    let all_keys: Vec<String> = match &b.statement {
        Some(st) => st.keys.clone(),
        None => b.requests.iter().map(|r| r.request.member_public_key.to_ascii_lowercase()).collect(),
    };
    let times: Vec<u64> = match &b.statement {
        Some(st) => vec![st.issued_at],
        None => b.requests.iter().map(|r| r.request.requested_at).collect(),
    };
    check_request_code(&record, &all_keys, &times, now_ms)?;
    let device = match &b.statement {
        Some(st) => {
            if st.swarm_public_key != record.swarm_public_key {
                return Err(format!("this request code is for another group ({})", st.swarm_public_key));
            }
            let h = st.hash();
            record.devices.insert(h.clone(), st.clone());
            Some(h)
        }
        None => None,
    };
    let mut passes = Vec::new();
    for r in &b.requests {
        let caps = role_cap(&r.role) & grant;
        if caps == 0 {
            continue;
        }
        let a = approve_request_in(&mut record, &r.request, swarm_public_key, member_label, ttl_secs, caps, limits, device.as_deref(), now_ms)?;
        passes.push((r.role.clone(), a));
    }
    if passes.is_empty() {
        return Err("that choice grants none of the keys in this request code".into());
    }
    keep_live_devices(&mut record);
    write_swarm(dir, &record)?;
    let creds: Vec<(String, MembershipCredential)> = passes.iter().map(|(r, a)| (r.clone(), a.credential.clone())).collect();
    let bundle = openhydra_network::swarm_enroll::PassBundle {
        version: openhydra_network::swarm_enroll::BUNDLE_VERSION,
        passes: creds.iter().map(|(role, c)| openhydra_network::swarm_enroll::RolePass { role: role.clone(), credential: c.clone() }).collect(),
        keysets: record.keychain.sets.clone(),
    }
    .to_magnet()
    .map_err(|e| e.to_string())?;
    Ok(BundleApproval { passes, bundle })
}

/// Fix plan H (H3): the member takes a pass bundle: each pass accepted as a bare code is, by the key
/// its capabilities bind (`identity_for`: the identity file for "consumer", "provider" or "control");
/// each must verify and be bound to that key. The view after the last.
pub fn accept_pass_bundle(dir: &Path, bundle: &str, identity_for: impl Fn(&str) -> PathBuf, label: &str, now_ms: u64) -> Result<SwarmView, String> {
    let b = openhydra_network::swarm_enroll::PassBundle::from_magnet(bundle).map_err(|e| e.to_string())?;
    // Third review (L3): every pass checked, and bound to this computer's key for it, before any is
    // stored: a bad later pass leaves nothing half-stored.
    let mut ready = Vec::new();
    for (code, p) in b.single_codes().map_err(|e| e.to_string())?.into_iter().zip(&b.passes) {
        let c = preview_credential(&code.1, now_ms).map_err(|e| format!("the {} pass: {e}", p.role))?;
        let kind = if c.has_capability(CAP_CONTROL) && !c.has_capability(CAP_SERVE) && !c.has_capability(CAP_PROVIDE) {
            "control"
        } else if c.has_capability(CAP_PROVIDE) && !c.has_capability(CAP_SERVE) {
            "provider"
        } else {
            "consumer"
        };
        let path = identity_for(kind);
        let id = Identity::load_or_create(&path).map_err(|e| format!("load identity: {e}"))?;
        let ours = keypair_public_hex(&id.keypair).map_err(|e| e.to_string())?;
        if !c.member_public_key.eq_ignore_ascii_case(&ours) {
            return Err(format!("the {} pass isn't for this device's key", p.role));
        }
        ready.push((path, code.1));
    }
    let mut view = None;
    for (path, code) in ready {
        view = Some(accept_credential_at(dir, &path, &code, label, now_ms)?);
    }
    view.ok_or_else(|| "an empty pass bundle".into())
}

/// Approve one pasted request into the owner record `record` (under the lock; not written). `device`
/// (fix plan H, H3): the device it is a key of, from a request bundle's statement; none: as found.
#[allow(clippy::too_many_arguments)]
fn approve_request_in(
    record: &mut SwarmRecord,
    req: &EnrollmentRequest,
    swarm_public_key: &str,
    member_label: &str,
    ttl_secs: u64,
    capabilities: u32,
    limits: Option<&MemberLimits>,
    device: Option<&str>,
    now_ms: u64,
) -> Result<ApprovedCredential, String> {
    if record.role != SwarmRole::Owner {
        return Err("only the swarm owner can approve members".to_string());
    }
    let secret = record
        .group_secret_key
        .clone()
        .ok_or_else(|| "owner record is missing its group key".to_string())?;
    let verified = verify_enrollment_request(req).map_err(|e| format!("bad enrollment request: {e}"))?;
    let member_pk = verified.request.member_public_key.to_ascii_lowercase();
    // If the request names a swarm, it must be THIS one (defends against approving into the wrong group).
    if !verified.request.swarm_public_key.is_empty()
        && !verified.request.swarm_public_key.eq_ignore_ascii_case(swarm_public_key)
    {
        return Err(format!(
            "enrollment request targets a different swarm ({}) than {swarm_public_key}",
            verified.request.swarm_public_key
        ));
    }
    if is_revoked(record, &member_pk) {
        return Err("this member is revoked; un-revoke before re-approving".to_string());
    }

    let _ = secret;
    if ensure_swarm_secret(record) {
        tracing::info!(swarm = %record.swarm_public_key, "a swarm secret made for an older swarm");
    }
    let expires_at = now_ms.saturating_add(ttl_secs.saturating_mul(1000));
    let kind = if capabilities == CAP_CONTROL { "control" } else if capabilities == CAP_PROVIDE { "provider" } else { "consumer" };
    let signed = issue_v3(
        record,
        &member_pk,
        &verified.request.member_openhydra_peer_id,
        capabilities,
        kind,
        now_ms,
        expires_at,
    )?;
    let signed = with_kept_claims(record, &member_pk, signed, now_ms)?;
    let signed = match limits.filter(|_| capabilities & CAP_SERVE != 0) {
        Some(l) => with_limits(record, signed, l, now_ms)?,
        None => signed,
    };
    // With the swarm's key sets when it has any (F34): pasted, a credential an issuing key signed
    // can be checked at once.
    let magnet = openhydra_network::membership::CredentialBundle { credential: signed.clone(), keysets: record.keychain.sets.clone() }
        .to_magnet()
        .map_err(|e| e.to_string())?;

    // Record the member (replace any prior entry for the same key — a re-approval refreshes it). Third
    // review (M2): a guest stays a guest.
    let renewable = record.members.iter().find(|m| m.is_active() && m.member_public_key == member_pk).is_none_or(|m| m.renewable);
    record.members.retain(|m| m.member_public_key != member_pk);
    let device = device.map(str::to_string).unwrap_or_else(|| device_of_key(record, &member_pk));
    record.members.push(MemberRecord {
        member_public_key: member_pk,
        member_openhydra_peer_id: verified.request.member_openhydra_peer_id.clone(),
        label: member_label.to_string(),
        issued_at: now_ms,
        expires_at,
        caps: capabilities,
        renewable,
        revoked_at: 0,
        device,
        claims: MemberClaims::of(&signed),
        lapse_rotated: false,
        renew_asked_at: 0,
        renew_once: false,
    });
    Ok(ApprovedCredential { credential: signed, magnet })
}

/// Revoke a member: add its key to the revocation set and mark its member record revoked (kept, so
/// the owner can list it). Idempotent.
pub fn revoke_member(dir: &Path, swarm_public_key: &str, member_public_key: &str) -> Result<(), String> {
    revoke_members(dir, swarm_public_key, &[member_public_key.to_string()])
}

/// Revoke several members at once: one new list, one move of the secret (fix plan B, F4).
pub fn revoke_members(dir: &Path, swarm_public_key: &str, member_public_keys: &[String]) -> Result<(), String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut record = read_swarm(dir, swarm_public_key)?
        .ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if record.role != SwarmRole::Owner {
        return Err("only the swarm owner can revoke members".to_string());
    }
    revoke_in(&mut record, member_public_keys, now_unix_ms())?;
    write_swarm(dir, &record)
}

/// [`revoke_members`] on a record in hand (the caller holds the lock and writes it).
fn revoke_in(record: &mut SwarmRecord, member_public_keys: &[String], now: u64) -> Result<(), String> {
    // A member key is 64 hex characters, stored in lower case: a revocation typed in capitals, or
    // mistyped, must not report success while changing nothing (review 2, 11 Nov).
    let mut keys = Vec::new();
    for k in member_public_keys {
        let key = k.trim().to_ascii_lowercase();
        if key.len() != 64 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("{k:?} is not a member public key (64 hex characters)"));
        }
        // With every other key of its device (fix plan G, D6).
        for d in device_keys(record, &key) {
            if !keys.contains(&d) {
                keys.push(d);
            }
        }
    }
    // When a credential for each key could last verify: its own expiry, and the end of every issuing
    // key valid now (one could have signed it a credential the owner never saw), plus the grace.
    // A key the owner never approved (and no issuing keys): nothing to bound it by, so kept for good.
    let issuers_end = record
        .keychain
        .view()
        .map(|v| v.keys.iter().filter(|k| k.not_after > now).map(|k| k.not_after).max().unwrap_or(0))
        .unwrap_or(0);
    for key in &keys {
        let own = record.members.iter().filter(|m| m.member_public_key.eq_ignore_ascii_case(key)).map(|m| m.expires_at).max();
        let latest = own.unwrap_or(0).max(issuers_end);
        let max_expiry = if own.is_none() && issuers_end == 0 { 0 } else { latest.saturating_add(RENEW_GRACE_MS) };
        if own.is_none() {
            tracing::warn!(member = %key, "not an approved member of this swarm; revoked anyway, so it can't be approved later");
        }
        record.revoked.insert(key.clone());
        record.revoked_log.entry(key.clone()).or_insert(RevokedEntry { revoked_at: now, max_expiry });
        for m in record.members.iter_mut().filter(|m| m.member_public_key.eq_ignore_ascii_case(key) && m.is_active()) {
            m.revoked_at = now;
        }
        record.outbox.retain(|o| !o.credential.member_public_key.eq_ignore_ascii_case(key));
        record.pending.retain(|p| !p.request.member_public_key.eq_ignore_ascii_case(key));
    }
    // Private swarms v2: a signed revocation list the swarm's other providers fetch, so the members
    // are refused everywhere, not only here.
    sign_owner_revocations(record, now)?;
    // And a new swarm secret (review 2 Dec: a revoked member kept the old one, and with it the
    // swarm's model list): members are told under the old one, and renew to get the new. Soon after
    // a move, the next waits a minute, so a burst of revocations moves it twice, not once each (F4).
    if now.saturating_sub(record.last_rotated_at) >= ROTATE_BATCH_MS {
        rotate_secret(record, now);
    } else if record.rotate_due_at == 0 {
        record.rotate_due_at = record.last_rotated_at + ROTATE_BATCH_MS;
    }
    Ok(())
}

/// Move the secret now if a batched move is due (the owner's swarm loop asks every tick). Returns
/// whether it moved.
pub fn rotate_if_due(dir: &Path, swarm_public_key: &str, now_ms: u64) -> Result<bool, String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let Some(mut record) = read_swarm(dir, swarm_public_key)? else { return Ok(false) };
    if record.role != SwarmRole::Owner || record.rotate_due_at == 0 || now_ms < record.rotate_due_at {
        return Ok(false);
    }
    rotate_secret(&mut record, now_ms);
    write_swarm(dir, &record)?;
    Ok(true)
}

/// Move an owner record to a new swarm secret (the next epoch). The old one is kept (for notices and
/// lists under its tag) until every credential issued under it has lapsed, [`MAX_PREV_SECRETS`] at
/// most.
fn rotate_secret(record: &mut SwarmRecord, now_ms: u64) {
    let lapse = record.members.iter().filter(|m| m.is_active()).map(|m| m.expires_at).max().unwrap_or(now_ms).max(now_ms).saturating_add(RENEW_GRACE_MS);
    if let Some(old) = record.swarm_secret.take() {
        record.prev_secrets.push((old, record.secret_epoch));
        record.prev_secret_retire.insert(record.secret_epoch, lapse);
    }
    retire_prev_secrets(record, now_ms);
    record.swarm_secret = Some(hex::encode(openhydra_network::swarm_blob::generate_swarm_secret()));
    record.secret_epoch = record.secret_epoch.saturating_add(1).max(1);
    record.last_rotated_at = now_ms;
    record.rotate_due_at = 0;
}

/// Drop earlier secrets whose credentials have all lapsed, and the oldest past [`MAX_PREV_SECRETS`].
fn retire_prev_secrets(record: &mut SwarmRecord, now_ms: u64) {
    let retire = record.prev_secret_retire.clone();
    record.prev_secrets.retain(|(_, e)| retire.get(e).is_none_or(|at| *at > now_ms));
    let extra = record.prev_secrets.len().saturating_sub(MAX_PREV_SECRETS);
    record.prev_secrets.drain(..extra);
    let kept: BTreeSet<u32> = record.prev_secrets.iter().map(|(_, e)| *e).collect();
    record.prev_secret_retire.retain(|e, _| kept.contains(e));
}

/// The keys the owner's next list carries: every revoked key, but those whose credentials can no
/// longer verify (fix plan D4: the published list is pruned, the owner's set never is).
fn published_revocations(record: &SwarmRecord, now_ms: u64) -> Vec<String> {
    let mut keys: Vec<(u64, &String)> = record
        .revoked
        .iter()
        .filter(|k| record.revoked_log.get(*k).is_none_or(|e| e.max_expiry == 0 || e.max_expiry > now_ms))
        .map(|k| (record.revoked_log.get(k).map_or(0, |e| e.revoked_at), k))
        .collect();
    // Newest first, so a long list's part 0 holds the latest revocations (fix plan B).
    keys.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(b.1)));
    keys.into_iter().map(|(_, k)| k.clone()).collect()
}

/// Sign the owner's revocation list again, from its revoked set (pruned), one version past any it
/// holds or has seen (fix plan B: a version that only moves forward, so members never ignore it).
fn sign_owner_revocations(record: &mut SwarmRecord, now_ms: u64) -> Result<(), String> {
    if record.restore_pending {
        return Err(RESTORING.into());
    }
    let group = current_root_secret(record).ok_or("owner record is missing its group key")?;
    let seen = record.revocations.parts.iter().chain(record.revocations.pending.iter()).map(|l| l.version).max().unwrap_or(0);
    let version = seen.saturating_add(1);
    let parts = openhydra_network::keyset::sign_revocation_parts_with_secret_hex(
        &record.swarm_public_key,
        version,
        now_ms,
        published_revocations(record, now_ms),
        group,
    )
    .map_err(|e| format!("sign the revocation list: {e}"))?;
    record.revocations = RevocationState { parts, ..Default::default() };
    Ok(())
}

pub fn now_unix_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Whether `member_public_key` is on `record`'s revoked list (hex keys, compared without regard to
/// case: older lists may hold a key as it was typed).
fn is_revoked(record: &SwarmRecord, member_public_key: &str) -> bool {
    record.revoked.iter().any(|r| r.eq_ignore_ascii_case(member_public_key))
}

// ── member operations ──

/// Build a signed enrollment request from THIS node's identity, to send to a swarm owner out-of-band.
/// `swarm_public_key` is an optional hint (from a card) of which swarm to join.
pub fn build_enrollment_request(
    identity: &Identity,
    swarm_public_key_hint: &str,
    label: &str,
    now_ms: u64,
) -> Result<EnrollmentRequestExport, String> {
    let req = EnrollmentRequest::new_unsigned(
        identity.openhydra_peer_id.clone(),
        swarm_public_key_hint,
        label,
        now_ms,
    );
    let signed =
        sign_enrollment_request(req, &identity.keypair).map_err(|e| format!("sign request: {e}"))?;
    let magnet = signed.to_magnet().map_err(|e| e.to_string())?;
    Ok(EnrollmentRequestExport { request: signed, magnet })
}

/// Load this node's identity from `identity_path` and build a signed enrollment request — the
/// desktop entry point (keeps identity loading in the agent, like `run_export`).
pub fn enroll_request_at(
    identity_path: &Path,
    swarm_public_key_hint: &str,
    label: &str,
    now_ms: u64,
) -> Result<EnrollmentRequestExport, String> {
    // Review 8 Dec (#13): a group key named must be one.
    let hint = openhydra_network::swarm_enroll::check_group_hint(swarm_public_key_hint).map_err(|_| openhydra_network::swarm_enroll::BAD_GROUP_KEY.to_string())?;
    let id = Identity::load_or_create(identity_path).map_err(|e| format!("load identity: {e}"))?;
    build_enrollment_request(&id, &hint, label, now_ms)
}

/// Load this node's identity from `identity_path` and accept a credential into `dir` — the desktop
/// entry point for the member accept flow.
pub fn accept_credential_at(
    dir: &Path,
    identity_path: &Path,
    credential_str: &str,
    label: &str,
    now_ms: u64,
) -> Result<SwarmView, String> {
    let id = Identity::load_or_create(identity_path).map_err(|e| format!("load identity: {e}"))?;
    accept_credential(dir, &id, credential_str, label, now_ms)
}

/// Accept a credential the owner returned: verify it is (a) validly signed by its group key, (b)
/// bound to OUR identity, and (c) unexpired, then persist it into a MEMBER record. Binding to our own
/// key means we refuse a credential minted for someone else. Returns the stored view.
///
/// **Capability routing (M5 dedicated control identity).** A `CAP_CONTROL`-only credential lands in
/// `control_credential` (it is bound to the *control* identity — a distinct key); anything granting
/// serve lands in `credential`. When a record for this swarm already exists we **merge** into it, so
/// accepting a control credential never clobbers a stored serve credential and vice versa (they are
/// bound to different keys and arrive in separate accept calls, one per identity).
pub fn accept_credential(
    dir: &Path,
    identity: &Identity,
    credential_str: &str,
    label: &str,
    now_ms: u64,
) -> Result<SwarmView, String> {
    let bundle = parse_credential(credential_str)?;
    let cred = bundle.credential;
    let our_pk = keypair_public_hex(&identity.keypair).map_err(|e| e.to_string())?;
    // Bind to our identity + verify signature/expiry (no revocation set on the member side — the
    // owner enforces revocation at serve time; an accepted credential can still be centrally revoked).
    // Checked with the swarm's key set when this node has it. One an issuing key signed can't be
    // checked before the key set arrives (with the swarm's blobs): its binding and expiry are, and
    // every provider verifies it in full before serving on it.
    // The key sets pasted with it are taken onto the chain this node holds (never in place of a
    // newer one: a set that doesn't follow on, or isn't signed by the root it must be, is left out).
    let mut chain = read_swarm(dir, &cred.swarm_public_key).ok().flatten().map(|r| r.keychain).unwrap_or_default();
    let mut sets = bundle.keysets;
    sets.sort_by_key(|s| s.version);
    for set in &sets {
        let _ = chain.add(&cred.swarm_public_key, set);
    }
    let keys = chain.view();
    // Review 2 Dec: a credential whose signature can't be checked is refused (its sealed secret
    // would otherwise be opened and kept, and anyone can seal a secret to a member's public key).
    // A swarm that uses issuing keys is joined with an invite link, whose answer carries its key set.
    match verify_credential_with(&cred, now_ms, &Trust { revoked: &BTreeSet::new(), keys: keys.as_ref() }) {
        Ok(_) => {}
        Err(MembershipError::UntrustedIssuer(_)) if keys.is_none() => {
            return Err("this credential was signed by one of the swarm's issuing keys, which this node doesn't know yet: \
                        join with the owner's invite link instead"
                .into())
        }
        Err(e) => return Err(format!("credential not valid for this node: {e}")),
    }
    if !cred.member_public_key.eq_ignore_ascii_case(&our_pk) {
        return Err(format!("credential not valid for this node: it is for {} not {our_pk}", cred.member_public_key));
    }

    // Route by capability: control-only → the dedicated control slot; Provide without Consume → the
    // provide slot (the provider key's credential); anything with serve → the serve slot (a legacy
    // dual-cap credential lands here and remains usable as a fallback, see Inc D), and also the
    // provide slot when it grants Provide (one key for both).
    let is_control_only = cred.has_capability(CAP_CONTROL) && !cred.has_capability(CAP_SERVE) && !cred.has_capability(CAP_PROVIDE);
    let is_provide_only = cred.has_capability(CAP_PROVIDE) && !cred.has_capability(CAP_SERVE);

    // The swarm secret sealed to our key (credentials v2): open it now, while we hold the key.
    let secret = if cred.sealed_secret.is_empty() {
        None
    } else {
        let s = open_sealed_secret(&cred.sealed_secret, cred.secret_epoch, &cred.swarm_public_key, &identity.keypair)
            .map_err(|e| format!("the credential's swarm secret doesn't open with this node's key: {e}"))?;
        Some((hex::encode(s), cred.secret_epoch))
    };

    // Merge into an existing record for this swarm so the two credentials (bound to different keys)
    // coexist; otherwise start a fresh MEMBER record.
    let _lock = SwarmsLock::acquire(dir)?;
    let mut record = read_swarm(dir, &cred.swarm_public_key)?.unwrap_or_else(|| {
        SwarmRecord::new(
            cred.swarm_public_key.clone(),
            if label.is_empty() { cred.swarm_label.clone() } else { label.to_string() },
            SwarmRole::Member,
            now_ms,
        )
    });
    if !label.is_empty() {
        record.label = label.to_string();
    }
    if let Some((s, epoch)) = secret {
        if record.role == SwarmRole::Member && epoch >= record.secret_epoch {
            record.swarm_secret = Some(s);
            record.secret_epoch = epoch;
        }
    }
    if is_control_only {
        record.control_credential = Some(cred);
    } else if is_provide_only {
        record.provide_credential = Some(cred);
    } else {
        if cred.has_capability(CAP_PROVIDE) {
            record.provide_credential = Some(cred.clone());
        }
        record.credential = Some(cred);
    }
    // The key sets it came with (they verified above, link by link).
    for set in &chain.sets {
        let _ = record.keychain.add(&record.swarm_public_key.clone(), set);
    }
    write_swarm(dir, &record)?;
    Ok(record.to_view())
}

/// How long the owner's credentials for itself last; renewed when less than a fifth is left.
pub const OWN_CREDENTIAL_TTL_MS: u64 = 90 * 24 * 3600 * 1000;

/// Whether `cred` still has more than a fifth of its life left at `now_ms`.
pub fn credential_is_fresh(cred: &MembershipCredential, now_ms: u64) -> bool {
    let life = cred.expires_at.saturating_sub(cred.issued_at);
    now_ms < cred.expires_at && cred.expires_at - now_ms > life / 5
}

/// Fix plan I (F48): a guest (a member whose credential isn't renewed) whose credential has lapsed
/// still holds the swarm secret: the secret moves on, once for every guest that lapsed since the
/// last pass. Whether it moved.
fn rotate_for_lapsed_guests(rec: &mut SwarmRecord, now_ms: u64) -> bool {
    if rec.role != SwarmRole::Owner {
        return false;
    }
    let mut lapsed = false;
    for m in rec.members.iter_mut().filter(|m| m.is_active() && !m.renewable && !m.lapse_rotated && now_ms >= m.expires_at) {
        m.lapse_rotated = true;
        lapsed = true;
    }
    if lapsed {
        tracing::info!(swarm = %rec.swarm_public_key, "a guest's credential lapsed: the swarm secret moves on");
        rotate_secret(rec, now_ms);
    }
    lapsed
}

/// Fix plan I/H: the owner makes a member a guest (`renewable` off: its credential runs out and the
/// secret moves on then) or a member again.
pub fn set_member_renewable(dir: &Path, swarm_public_key: &str, member_public_key: &str, renewable: bool) -> Result<(), String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner changes a member".into());
    }
    let keys = device_keys(&rec, member_public_key);
    let mut found = false;
    for m in rec.members.iter_mut().filter(|m| m.is_active() && keys.iter().any(|k| k.eq_ignore_ascii_case(&m.member_public_key))) {
        m.renewable = renewable;
        m.lapse_rotated = false;
        found = true;
    }
    if !found {
        return Err("no such member".into());
    }
    write_swarm(dir, &rec)
}

/// Fix plan I: the owner moves the swarm's secret on now (`swarm rotate-secret`): members renew for
/// the new one; a member that leaked the old one learns nothing from the swarm's blobs from then on.
pub fn rotate_secret_now(dir: &Path, swarm_public_key: &str, now_ms: u64) -> Result<u32, String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner moves its secret".into());
    }
    ensure_swarm_secret(&mut rec);
    rotate_secret(&mut rec, now_ms);
    write_swarm(dir, &rec)?;
    Ok(rec.secret_epoch)
}

/// Fix plan F: an owner record from before v2, brought up to date where it stands: its earlier
/// revocations enter the log (when unknown: kept for good) and the signed list. Whether it changed.
fn upgrade_in_place(rec: &mut SwarmRecord, now_ms: u64) -> bool {
    if rec.role != SwarmRole::Owner {
        return false;
    }
    let missing: Vec<String> = rec.revoked.iter().map(|k| k.to_ascii_lowercase()).filter(|k| !rec.revoked_log.contains_key(k)).collect();
    if missing.is_empty() {
        return false;
    }
    for k in &missing {
        rec.revoked_log.insert(k.clone(), RevokedEntry { revoked_at: now_ms, max_expiry: 0 });
    }
    tracing::info!(swarm = %rec.swarm_public_key, n = missing.len(), "earlier revocations entered the swarm's log");
    let _ = sign_owner_revocations(rec, now_ms);
    true
}

/// The owner's credentials for its own machine (private swarms v2): for every swarm this node owns,
/// a Consume credential bound to `consumer`'s key (so its gateway can use members' models) and a
/// Provide credential bound to `provider`'s key (so members trust its provider and its adverts).
/// Issued at first and renewed when less than a fifth of their life is left; older swarms get their
/// swarm secret here too. Returns how many records changed. Either identity may be absent (a node
/// running only one role).
pub fn ensure_own_credentials(dir: &Path, consumer: Option<&Identity>, provider: Option<&Identity>, now_ms: u64) -> usize {
    let Ok(entries) = std::fs::read_dir(dir) else { return 0 };
    let Ok(_lock) = SwarmsLock::acquire(dir) else { return 0 };
    let consumer_pk = consumer.and_then(|i| keypair_public_hex(&i.keypair).ok());
    let provider_pk = provider.and_then(|i| keypair_public_hex(&i.keypair).ok());
    let mut changed = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Some(mut rec) = parse_swarm_file(&path) else { continue };
        if rec.role != SwarmRole::Owner || rec.group_secret_key.is_none() || rec.restore_pending {
            continue;
        }
        let mut dirty = ensure_swarm_secret(&mut rec);
        dirty |= upgrade_in_place(&mut rec, now_ms);
        dirty |= rotate_for_lapsed_guests(&mut rec, now_ms);
        // Issued again when running out, or when its signer can't be trusted any more or nears its
        // end (fix plan C: a root rotated, an issuing key retired or ending).
        let wants = |rec: &SwarmRecord, held: &Option<MembershipCredential>, pk: &str, cap: u32| {
            !held.as_ref().is_some_and(|c| {
                c.member_public_key.eq_ignore_ascii_case(pk)
                    && c.has_capability(cap)
                    && c.secret_epoch == rec.secret_epoch
                    && !credential_needs_renewal(rec, c, now_ms)
            })
        };
        let until = now_ms.saturating_add(OWN_CREDENTIAL_TTL_MS);
        if let Some(pk) = consumer_pk.as_deref() {
            if wants(&rec, &rec.credential, pk, CAP_SERVE) {
                match issue_v3(&rec, pk, "", CAP_SERVE, "consumer", now_ms, until) {
                    Ok(c) => {
                        rec.credential = Some(c);
                        dirty = true;
                    }
                    Err(e) => tracing::warn!(swarm = %rec.swarm_public_key, %e, "own consume credential not issued"),
                }
            }
        }
        if let Some(pk) = provider_pk.as_deref() {
            if wants(&rec, &rec.provide_credential, pk, CAP_PROVIDE) {
                match issue_v3(&rec, pk, "", CAP_PROVIDE, "provider", now_ms, until) {
                    Ok(c) => {
                        rec.provide_credential = Some(c);
                        dirty = true;
                    }
                    Err(e) => tracing::warn!(swarm = %rec.swarm_public_key, %e, "own provide credential not issued"),
                }
            }
        }
        if dirty && write_swarm(dir, &rec).is_ok() {
            changed += 1;
        }
    }
    changed
}

// ── online enrollment (2 Dec 2026) ──

/// Requests waiting for an owner at most per swarm, and how long an approved credential waits.
const MAX_PENDING: usize = 64;
/// Devices waiting on one invite at most (fix plan J, F45).
pub const MAX_PENDING_PER_INVITE: usize = 8;
/// Devices an invite approved by hand lets in at most, when the app makes it (fix plan J, F45).
pub const HAND_INVITE_USES: u32 = 10;

/// Fix plan J (F45): the requests still waiting at `now_ms`: not older than [`PENDING_KEEP_MS`], and
/// their invite still open (a request from before invites were kept, by age alone).
fn prune_pending(rec: &mut SwarmRecord, now_ms: u64) {
    let swarm = rec.swarm_public_key.clone();
    let live: BTreeSet<String> = rec
        .invites
        .iter()
        .filter(|i| now_ms < i.expires_at)
        .map(|i| openhydra_network::swarm_enroll::code_hash(&swarm, &i.code))
        .collect();
    rec.pending.retain(|p| now_ms.saturating_sub(p.received_at) < PENDING_KEEP_MS && (p.invite.is_empty() || live.contains(&p.invite)));
}
const OUTBOX_KEEP_MS: u64 = 24 * 3600 * 1000;
/// An expired credential may still be renewed this long after it ran out.
pub const RENEW_GRACE_MS: u64 = 7 * 24 * 3600 * 1000;

fn caps_for_role(role: &str) -> u32 {
    match role {
        "consume" => CAP_SERVE,
        "provide" => CAP_PROVIDE,
        // Never online (review 2 Dec): a requester could pick it, and one click approved it.
        "control" => 0,
        "both" | "member" | "" => DEFAULT_MEMBER_CAPS,
        _ => 0,
    }
}

/// Fix plan H (H7): what the invite a pending request came with lets it be granted at most: the
/// grant copied into it at join; for a request saved before that was kept, its invite's while the
/// owner still holds it (looked up by its code's hash); else nothing beyond what its role asks
/// (`u32::MAX`: such a request is granted exactly what it was before).
fn invite_cap(rec: &SwarmRecord, p: &PendingRequest) -> u32 {
    if let Some(c) = p.invite_caps {
        return c;
    }
    if p.invite.is_empty() {
        return u32::MAX;
    }
    let swarm = &rec.swarm_public_key;
    rec.invites.iter().find(|i| openhydra_network::swarm_enroll::code_hash(swarm, &i.code) == p.invite).map_or(u32::MAX, |i| i.caps)
}

/// The keys waiting of the device `p` belongs to (itself, with no device), each with what
/// approving it grants: what its role asks, within what its invite allowed (H7) and within `caps`
/// when the owner chose less. 0: nothing (that key is declined).
fn pending_device_grants(rec: &SwarmRecord, p: &PendingRequest, caps: Option<u32>) -> Vec<(PendingRequest, u32)> {
    let device: Vec<PendingRequest> = if p.device.is_empty() {
        vec![p.clone()]
    } else {
        rec.pending.iter().filter(|q| q.device == p.device).cloned().collect()
    };
    device
        .into_iter()
        .map(|q| {
            let k = caps_for_role(&q.role) & invite_cap(rec, &q) & caps.unwrap_or(u32::MAX);
            (q, k)
        })
        .collect()
}

/// Fix plan H (H18): the limits an owner sets on what a member may use: its teams and models (the
/// other claims are left as the record holds them). None: that list as the record holds it; an
/// empty list: no limit.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemberLimits {
    #[serde(default)]
    pub teams: Option<Vec<String>>,
    #[serde(default)]
    pub models: Option<Vec<String>>,
}

/// Longest team or model name a limit takes.
const LIMIT_ITEM_MAX_CHARS: usize = 128;

impl MemberLimits {
    /// Each item trimmed, blanks dropped, each once (first kept); refused when one has a control
    /// character or is too long, or when there are more than a credential carries.
    pub fn cleaned(teams: Option<&[String]>, models: Option<&[String]>) -> Result<MemberLimits, String> {
        let clean = |what: &str, items: &[String]| -> Result<Vec<String>, String> {
            let mut out: Vec<String> = Vec::new();
            for i in items.iter().map(|i| i.trim()).filter(|i| !i.is_empty()) {
                if i.chars().any(char::is_control) || i.chars().count() > LIMIT_ITEM_MAX_CHARS {
                    return Err(format!("a {what} name must be one line of at most {LIMIT_ITEM_MAX_CHARS} characters"));
                }
                if !out.iter().any(|o| o == i) {
                    out.push(i.to_string());
                }
            }
            if out.len() > openhydra_network::membership::MAX_CLAIM_ITEMS {
                return Err(format!("at most {} {what}s", openhydra_network::membership::MAX_CLAIM_ITEMS));
            }
            Ok(out)
        };
        Ok(MemberLimits { teams: teams.map(|t| clean("team", t)).transpose()?, models: models.map(|m| clean("model", m)).transpose()? })
    }

    /// Whether it changes nothing (neither list given).
    pub fn is_empty(&self) -> bool {
        self.teams.is_none() && self.models.is_none()
    }

    fn apply_to(&self, claims: &mut MemberClaims) {
        if let Some(t) = &self.teams {
            claims.teams = t.clone();
        }
        if let Some(m) = &self.models {
            claims.models = m.clone();
        }
    }
}

fn kind_for_caps(caps: u32) -> &'static str {
    if caps == CAP_CONTROL {
        "control"
    } else if caps == CAP_PROVIDE {
        "provider"
    } else {
        "consumer"
    }
}

/// The owner makes an invite for its swarm: its node's peer id and addresses (the ones members
/// dial), valid for `ttl_ms`; with `auto_approve`, a request carrying its code is approved without
/// asking (with at most `caps`). Returns the `openhydra:invite:` string to share.
pub fn create_invite(
    dir: &Path,
    swarm_public_key: &str,
    owner_peer_id: &str,
    owner_addrs: &[String],
    ttl_ms: u64,
    auto_approve: bool,
    caps: u32,
    credential_ttl_secs: u64,
    max_uses: u32,
    now_ms: u64,
) -> Result<String, String> {
    if caps & CAP_CONTROL != 0 {
        return Err("an invite can't grant rig control".into());
    }
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner can invite".into());
    }
    if rec.restore_pending {
        return Err(RESTORING.into());
    }
    let group = rec.group_secret_key.clone().ok_or("owner record is missing its group key")?;
    let root_secret = rec.root_secret.clone();
    let handovers: Vec<openhydra_network::keyset::KeySet> = rec.keychain.sets.iter().filter(|s| !s.successor_root.is_empty()).cloned().collect();
    let code = hex::encode(openhydra_network::swarm_blob::generate_swarm_secret()[..16].to_vec());
    let expires_at = now_ms.saturating_add(ttl_ms);
    let invite = openhydra_network::swarm_enroll::Invite {
        swarm_public_key: String::new(),
        swarm_label: rec.label.clone(),
        owner_peer_id: owner_peer_id.to_string(),
        owner_addrs: owner_addrs.iter().take(openhydra_network::swarm_enroll::MAX_INVITE_ADDRS).cloned().collect(),
        code: code.clone(),
        expires_at,
        signer_key: String::new(),
        handovers: Vec::new(),
        locator_key: String::new(),
        nodes: rec
            .owner_nodes
            .iter()
            .filter(|(p, n)| p.as_str() != owner_peer_id && now_ms < n.expires_at)
            .take(openhydra_network::swarm_enroll::MAX_INVITE_NODES)
            .map(|(p, n)| openhydra_network::swarm_enroll::InviteNode { peer_id: p.clone(), addrs: n.addrs.clone() })
            .collect(),
        // Fix plan H (H8): signed, for the joiner's app to say truthfully.
        auto_approve,
        signature: String::new(),
    };
    // Fix plan A: the locator key, made now if the swarm has none yet.
    if rec.locator_key.is_none() {
        rec.locator_key = Some(hex::encode(openhydra_network::swarm_blob::generate_swarm_secret()));
    }
    let invite = openhydra_network::swarm_enroll::Invite { locator_key: rec.locator_key.clone().unwrap_or_default(), ..invite };
    // After a root rotation, signed by the current root with the hand-overs (fix plan C): the old
    // root, retired, may have leaked.
    let invite = match root_secret {
        Some(root) => invite.sign_by_root(&rec.swarm_public_key, &root, handovers),
        None => invite.sign(&group),
    }
    .map_err(|e| format!("sign the invite: {e}"))?;
    rec.invites.retain(|i| i.expires_at > now_ms);
    rec.invites.push(InviteRecord { code, expires_at, auto_approve, caps, ttl_secs: credential_ttl_secs, max_uses, uses: 0, created_at: now_ms });
    write_swarm(dir, &rec)?;
    invite.to_magnet().map_err(|e| e.to_string())
}

/// Issue, record and queue a member's credential (owner record `rec`, under the lock). `limits`
/// (H18), when given, replace the teams and models its record keeps, on a key that uses the swarm.
#[allow(clippy::too_many_arguments)]
fn approve_into(rec: &mut SwarmRecord, req: &EnrollmentRequest, caps: u32, ttl_secs: u64, requested_by: &str, device: &str, limits: Option<&MemberLimits>, now_ms: u64) -> Result<MembershipCredential, String> {
    let member_pk = req.member_public_key.to_ascii_lowercase();
    if is_revoked(rec, &member_pk) {
        return Err("this member is revoked".into());
    }
    ensure_swarm_secret(rec);
    let expires_at = now_ms.saturating_add(ttl_secs.saturating_mul(1000));
    let cred = issue_v3(rec, &member_pk, &req.member_openhydra_peer_id, caps, kind_for_caps(caps), now_ms, expires_at)?;
    let cred = with_kept_claims(rec, &member_pk, cred, now_ms)?;
    let cred = match limits.filter(|_| caps & CAP_SERVE != 0) {
        Some(l) => with_limits(rec, cred, l, now_ms)?,
        None => cred,
    };
    // Third review (M2): approved again, a guest stays a guest (the guest switch changes that).
    let renewable = rec.members.iter().find(|m| m.is_active() && m.member_public_key == member_pk).is_none_or(|m| m.renewable);
    rec.members.retain(|m| m.member_public_key != member_pk);
    rec.members.push(MemberRecord {
        member_public_key: member_pk.clone(),
        member_openhydra_peer_id: req.member_openhydra_peer_id.clone(),
        label: req.label.clone(),
        issued_at: now_ms,
        expires_at,
        caps,
        renewable,
        revoked_at: 0,
        device: device.to_string(),
        claims: MemberClaims::of(&cred),
        lapse_rotated: false,
        renew_asked_at: 0,
        renew_once: false,
    });
    rec.pending.retain(|p| !p.request.member_public_key.eq_ignore_ascii_case(&member_pk));
    rec.outbox.retain(|o| !o.credential.member_public_key.eq_ignore_ascii_case(&member_pk) && now_ms.saturating_sub(o.approved_at) < OUTBOX_KEEP_MS);
    rec.outbox.push(OutboxEntry { credential: cred.clone(), approved_at: now_ms, requested_by: requested_by.to_string() });
    Ok(cred)
}

/// Default lifetime of a credential approved online (90 days, as the app's).
pub const DEFAULT_CREDENTIAL_TTL_SECS: u64 = 90 * 24 * 3600;

/// The owner approves a request that came in online: the credential waits for the member to collect
/// it. `caps` none: what the member asked for (within what its invite allowed, H7).
pub fn approve_pending(dir: &Path, swarm_public_key: &str, member_public_key: &str, caps: Option<u32>, ttl_secs: u64, now_ms: u64) -> Result<MembershipCredential, String> {
    approve_pending_with(dir, swarm_public_key, member_public_key, caps, None, ttl_secs, now_ms)
}

/// What approving a waiting device would do (fix plan H, H4): for the owner's confirmation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingApproval {
    pub label: String,
    /// The device's code (H6), or its key's fingerprint without a device.
    pub device_code: String,
    /// What its keys would be granted, together (H7: within its invite), and how many keys.
    pub grants: u32,
    pub keys: usize,
    /// Third review (M2): "guest" or "member" when the device is in the group already.
    pub existing: Option<&'static str>,
}

/// [`approve_pending_with`]'s outcome, without approving (fix plan H, H4).
pub fn preview_pending_approval(dir: &Path, swarm_public_key: &str, member_public_key: &str, caps: Option<u32>, now_ms: u64) -> Result<PendingApproval, String> {
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner can approve members".into());
    }
    prune_pending(&mut rec, now_ms);
    let p = rec
        .pending
        .iter()
        .find(|p| p.request.member_public_key.eq_ignore_ascii_case(member_public_key))
        .cloned()
        .ok_or("no such request waiting (it may have expired with its invite)")?;
    let grants = pending_device_grants(&rec, &p, caps);
    Ok(PendingApproval {
        label: p.request.label.clone(),
        device_code: code_of(&rec.devices, &p.device, &p.request.member_public_key),
        grants: grants.iter().fold(0, |a, (_, k)| a | k),
        keys: grants.iter().filter(|(_, k)| *k != 0).count(),
        existing: existing_of(&rec, &device_keys(&rec, &p.request.member_public_key)),
    })
}

/// [`approve_pending`] with the owner's limits on what the member may use (fix plan H, H18; none:
/// what its record keeps).
pub fn approve_pending_with(
    dir: &Path,
    swarm_public_key: &str,
    member_public_key: &str,
    caps: Option<u32>,
    limits: Option<&MemberLimits>,
    ttl_secs: u64,
    now_ms: u64,
) -> Result<MembershipCredential, String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner can approve members".into());
    }
    prune_pending(&mut rec, now_ms);
    let p = rec
        .pending
        .iter()
        .find(|p| p.request.member_public_key.eq_ignore_ascii_case(member_public_key))
        .cloned()
        .ok_or("no such request waiting (it may have expired with its invite)")?;
    if caps.is_some_and(|c| c == 0 || c & CAP_CONTROL != 0) || caps_for_role(&p.role) == 0 {
        return Err("rig control is granted with `swarm approve --grant control`, not to an online request".into());
    }
    // The whole device (fix plan G, D6): each of its keys gets what its request asked, within what
    // its invite allowed (fix plan H, H7: the auto-approve path's cap, by hand too) and within
    // `caps` when given; a key left with nothing is turned down, as the auto-approve path does (the
    // device is "approved to use, not to serve").
    let (mut asked, mut first) = (None, None);
    for (q, k) in pending_device_grants(&rec, &p, caps) {
        if k == 0 {
            rec.pending.retain(|x| !x.request.member_public_key.eq_ignore_ascii_case(&q.request.member_public_key));
            continue;
        }
        let cred = approve_into(&mut rec, &q.request, k, ttl_secs, &q.from_peer, &q.device, limits, now_ms)?;
        if q.request.member_public_key.eq_ignore_ascii_case(member_public_key) {
            asked = Some(cred.clone());
        }
        first.get_or_insert(cred);
    }
    // The key named may be the one declined (its device's other keys approved): their credential.
    let Some(cred) = asked.or(first) else {
        return Err(if caps.is_some() { "that grant leaves this device nothing".into() } else { "this device's invite doesn't allow what it asks".into() });
    };
    // One use of its invite, per device (fix plan J, F45).
    let swarm = rec.swarm_public_key.clone();
    if let Some(inv) = rec.invites.iter_mut().find(|i| !p.invite.is_empty() && openhydra_network::swarm_enroll::code_hash(&swarm, &i.code) == p.invite) {
        inv.uses = inv.uses.saturating_add(1);
    }
    write_swarm(dir, &rec)?;
    Ok(cred)
}

/// The owner turns a request down, with every other key of its device (they are dropped; the member
/// is told it was refused when it asks).
pub fn deny_pending(dir: &Path, swarm_public_key: &str, member_public_key: &str) -> Result<(), String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    let now = now_unix_ms();
    for k in device_keys(&rec, member_public_key) {
        rec.pending.retain(|p| !p.request.member_public_key.eq_ignore_ascii_case(&k));
        rec.denied.push((k, now));
    }
    keep_live_devices(&mut rec);
    write_swarm(dir, &rec)
}

/// Fix plan J (F44, Sam 3 Dec 2026): a member approved again keeps the claims its record holds (the
/// owner changes them with [`set_member_claims`], not by approving again): `cred`, just issued
/// without claims, signed again with them.
fn with_kept_claims(rec: &SwarmRecord, member_pk: &str, mut cred: MembershipCredential, now_ms: u64) -> Result<MembershipCredential, String> {
    let Some(claims) = rec.members.iter().find(|m| m.is_active() && m.member_public_key.eq_ignore_ascii_case(member_pk)).map(|m| m.claims.clone()).filter(|c| !c.is_empty()) else {
        return Ok(cred);
    };
    cred.signature.clear();
    claims.apply(&mut cred);
    sign_as_owner(rec, cred, now_ms)
}

/// Fix plan J (F44): the owner sets a member's claims (teams, models, …) on its record; its next
/// credential, at renewal or approval, carries them.
pub fn set_member_claims(dir: &Path, swarm_public_key: &str, member_public_key: &str, claims: MemberClaims) -> Result<(), String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner grants claims".into());
    }
    let m = rec
        .members
        .iter_mut()
        .find(|m| m.is_active() && m.member_public_key.eq_ignore_ascii_case(member_public_key))
        .ok_or("no such member")?;
    m.claims = claims;
    write_swarm(dir, &rec)
}

/// `cred`, just issued, signed again with `limits` in place of its teams and models (fix plan H,
/// H18); its other claims as they were.
fn with_limits(rec: &SwarmRecord, mut cred: MembershipCredential, limits: &MemberLimits, now_ms: u64) -> Result<MembershipCredential, String> {
    let mut claims = MemberClaims::of(&cred);
    limits.apply_to(&mut claims);
    cred.signature.clear();
    claims.apply(&mut cred);
    sign_as_owner(rec, cred, now_ms)
}

/// Fix plan H (H18): the owner changes what a member's device may use (teams, models; the other
/// claims kept): on its keys that use the swarm (all of them when none does), from their next
/// credential, at renewal or approval.
pub fn set_member_limits(dir: &Path, swarm_public_key: &str, member_public_key: &str, limits: &MemberLimits) -> Result<(), String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner limits a member".into());
    }
    let keys = device_keys(&rec, member_public_key);
    let of_device = |m: &MemberRecord| m.is_active() && keys.iter().any(|k| k.eq_ignore_ascii_case(&m.member_public_key));
    if !rec.members.iter().any(of_device) {
        return Err("no such member".into());
    }
    // Third review (L10): limits are on using the group; a record from before grants were kept
    // (caps 0) may use it.
    let using = |m: &MemberRecord| m.caps & CAP_SERVE != 0 || m.caps == 0;
    if !rec.members.iter().any(|m| of_device(m) && using(m)) {
        return Err(ONLY_SERVES.into());
    }
    for m in rec.members.iter_mut().filter(|m| of_device(m) && using(m)) {
        limits.apply_to(&mut m.claims);
    }
    write_swarm(dir, &rec)
}

/// Third review (L10): limits on a device that only serves.
pub const ONLY_SERVES: &str = "this device only serves; limits apply to using the group";

/// Fix plan H (H17): the owner turns automatic renewal on or off for its swarm. Off, a member's
/// renewal is refused ([`AUTO_RENEW_OFF`]); the owner can still approve a device again by hand.
pub fn set_auto_renew(dir: &Path, swarm_public_key: &str, on: bool) -> Result<(), String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner changes its renewals".into());
    }
    if rec.auto_renew != on {
        rec.auto_renew = on;
        // Review 8 Dec (#4): a hand renewal, or an ask, from before the switch doesn't carry over.
        for m in rec.members.iter_mut() {
            m.renew_once = false;
            m.renew_asked_at = 0;
        }
        write_swarm(dir, &rec)?;
    }
    Ok(())
}

/// Third review (L8): a hand renewal while automatic renewal is on.
pub const RENEWS_BY_ITSELF: &str = "automatic renewal is on: this device's pass renews by itself";

/// Fix plan H (H17): the owner renews a member's device by hand while automatic renewal is off: its
/// keys' next renewal is granted (once), as each record grants. The device asks again within the
/// hour, or at once when its app's "Try now" is pressed.
pub fn allow_renewal(dir: &Path, swarm_public_key: &str, member_public_key: &str) -> Result<(), String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner renews a member".into());
    }
    // Third review (L8): with automatic renewal on, its pass renews by itself (checked under the
    // lock, so a switch while the owner's dialog was open counts).
    if rec.auto_renew {
        return Err(RENEWS_BY_ITSELF.into());
    }
    let keys = device_keys(&rec, member_public_key);
    let mut found = false;
    for m in rec.members.iter_mut().filter(|m| m.is_active() && keys.iter().any(|k| k.eq_ignore_ascii_case(&m.member_public_key))) {
        m.renew_once = true;
        found = true;
    }
    if !found {
        return Err("no such member".into());
    }
    write_swarm(dir, &rec)
}

/// Fix plan D (D2): the owner changes its swarm's catalogue: adds (or updates) and removes names.
/// Signed by the current root, its version one past the last. Returns the new version (the old
/// one when nothing changed).
pub fn catalogue_change(
    dir: &Path,
    swarm_public_key: &str,
    add: Vec<openhydra_network::swarm_blob::CatalogueEntry>,
    remove: &[String],
    now_ms: u64,
) -> Result<u64, String> {
    use openhydra_network::swarm_blob::{sign_catalogue, SwarmCatalogue};
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner changes its catalogue".into());
    }
    if rec.restore_pending {
        return Err(RESTORING.into());
    }
    let old = rec.catalogue.clone().unwrap_or(SwarmCatalogue {
        swarm_public_key: rec.swarm_public_key.clone(),
        version: 0,
        issued_at_ms: 0,
        entries: Vec::new(),
        signer_key: String::new(),
        signature: String::new(),
    });
    let mut entries: BTreeMap<String, openhydra_network::swarm_blob::CatalogueEntry> = old.entries.iter().map(|e| (e.name.clone(), e.clone())).collect();
    for e in add {
        let name = e.name.trim().to_string();
        if name.is_empty() {
            return Err("a catalogue name can't be empty".into());
        }
        rec.proposed.remove(&name);
        rec.ignored_names.remove(&name);
        entries.insert(name.clone(), openhydra_network::swarm_blob::CatalogueEntry { name, ..e });
    }
    for r in remove {
        entries.remove(r.trim());
    }
    let new_entries: Vec<_> = entries.into_values().collect();
    if rec.catalogue.is_some() && new_entries == old.entries {
        return Ok(old.version);
    }
    let root = current_root_secret(&rec).cloned().ok_or("owner record is missing its group key")?;
    let signed = sign_catalogue(SwarmCatalogue { version: old.version.saturating_add(1), issued_at_ms: now_ms, entries: new_entries, ..old }, &root).map_err(|e| e.to_string())?;
    let v = signed.version;
    rec.catalogue = Some(signed);
    write_swarm(dir, &rec)?;
    Ok(v)
}

/// Fix plan D: a catalogue entry as typed: `NAME`, `NAME=CANONICAL`, `NAME@DIGEST` or
/// `NAME=CANONICAL@DIGEST`.
pub fn parse_catalogue_entry(s: &str) -> Result<openhydra_network::swarm_blob::CatalogueEntry, String> {
    let (rest, digest) = match s.rsplit_once('@') {
        Some((r, d)) => (r, d.trim().to_string()),
        None => (s, String::new()),
    };
    let (name, canonical) = match rest.split_once('=') {
        Some((n, c)) => (n.trim().to_string(), c.trim().to_string()),
        None => (rest.trim().to_string(), String::new()),
    };
    if name.is_empty() {
        return Err(format!("{s:?}: no model name"));
    }
    Ok(openhydra_network::swarm_blob::CatalogueEntry { name, canonical_id: canonical, digest })
}

/// Fix plan D: the owner ignores a proposed name (it stops showing; adding it later still works).
pub fn ignore_proposed(dir: &Path, swarm_public_key: &str, name: &str) -> Result<(), String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner reviews proposed names".into());
    }
    rec.ignored_names.insert(name.trim().to_string());
    write_swarm(dir, &rec)
}

/// Fix plan D: names members advertise that the owner's catalogue lacks, noted for the owner (32 at
/// most kept).
pub fn note_proposed(dir: &Path, swarm_public_key: &str, names: &[String], now_ms: u64) {
    if names.is_empty() {
        return;
    }
    let Ok(_lock) = SwarmsLock::acquire(dir) else { return };
    let Ok(Some(mut rec)) = read_swarm(dir, swarm_public_key) else { return };
    if rec.role != SwarmRole::Owner {
        return;
    }
    let before = rec.proposed.len();
    for n in names {
        if rec.proposed.len() >= 32 {
            break;
        }
        rec.proposed.entry(n.clone()).or_insert(now_ms);
    }
    if rec.proposed.len() != before {
        if let Err(e) = write_swarm(dir, &rec) {
            tracing::warn!(%e, "swarm record not saved");
        }
    }
}

/// Fix plan D: a member takes a catalogue its swarm's current root signed, newer than the one it
/// holds (an older one is refused). Whether it was taken.
pub fn apply_catalogue(dir: &Path, swarm_public_key: &str, c: &openhydra_network::swarm_blob::SwarmCatalogue) -> bool {
    let Ok(_lock) = SwarmsLock::acquire(dir) else { return false };
    let Ok(Some(mut rec)) = read_swarm(dir, swarm_public_key) else { return false };
    if rec.role != SwarmRole::Member || rec.catalogue.as_ref().is_some_and(|h| c.version <= h.version) {
        return false;
    }
    let root = rec.keychain.view().map(|v| v.current_root).unwrap_or_else(|| rec.swarm_public_key.clone());
    if openhydra_network::swarm_blob::verify_catalogue(c, &rec.swarm_public_key, &root).is_err() {
        return false;
    }
    rec.catalogue = Some(c.clone());
    write_swarm(dir, &rec).is_ok()
}

/// Fix plan I (D5): a passphrase backup of a swarm this node owns, for [`import_backup`] on another
/// machine. Invite codes and waiting requests are left out. The record notes what it held, so the app
/// can say when a later rotation has made it stale.
pub fn export_backup(dir: &Path, swarm_public_key: &str, passphrase: &str, now_ms: u64) -> Result<String, String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner backs a swarm up".into());
    }
    if rec.restore_pending {
        return Err(RESTORING.into());
    }
    if rec.recovery_secret.is_none() {
        rec.recovery_secret = Some(hex::encode(openhydra_network::swarm_blob::generate_swarm_secret()));
    }
    let mut copy = rec.clone();
    copy.invites.clear();
    copy.pending.clear();
    copy.outbox.clear();
    copy.backup = None;
    let plain = serde_json::to_vec(&copy).map_err(|e| e.to_string())?;
    let sealed = crate::swarm_backup::seal(&plain, passphrase)?;
    rec.backup = Some(rec.backup_mark(now_ms));
    write_swarm(dir, &rec)?;
    Ok(sealed)
}

/// Fix plan I (D5, D10): write a backup to `path`, readable only by this user (Unix: 0600 from
/// creation; Windows: this user's access only).
pub fn write_backup_file(path: &Path, text: &str) -> Result<(), String> {
    write_private_file(path, text)?;
    crate::file_access::restrict_to_user(path)
}

/// Fix plan I (D5): restore a swarm from a backup onto this machine. It signs nothing until it has
/// caught up with the swarm ([`finish_restore`], which the running node does online). For a lost
/// machine (`lost_machine`), that machine's own keys are revoked then, and the root rotated.
pub fn import_backup(dir: &Path, text: &str, passphrase: &str, lost_machine: bool) -> Result<SwarmView, String> {
    let plain = crate::swarm_backup::open(text, passphrase)?;
    let mut rec: SwarmRecord = serde_json::from_slice(&plain).map_err(|e| format!("the backup's record: {e}"))?;
    if rec.role != SwarmRole::Owner || rec.group_secret_key.is_none() || !is_valid_swarm_key(&rec.swarm_public_key) {
        return Err("that backup isn't of a swarm's owner".into());
    }
    let _lock = SwarmsLock::acquire(dir)?;
    if read_swarm(dir, &rec.swarm_public_key)?.is_some() {
        return Err("this swarm is already on this device".into());
    }
    rec.restore_revoke = if lost_machine {
        [&rec.credential, &rec.provide_credential, &rec.control_credential].into_iter().flatten().map(|c| c.member_public_key.to_ascii_lowercase()).collect()
    } else {
        Vec::new()
    };
    // Its own credentials were the old machine's; this machine's are issued once it has caught up.
    rec.credential = None;
    rec.provide_credential = None;
    rec.control_credential = None;
    rec.restore_pending = true;
    rec.backup = None;
    rec.restored_at = now_unix_ms();
    write_swarm(dir, &rec)?;
    Ok(rec.to_view())
}

/// What a restoring owner read of its swarm (fix plan I, D5), from how many sources.
#[derive(Debug, Default)]
pub struct RestoreFindings {
    /// Distinct bootstraps that answered: the gate ([`MIN_RESTORE_BOOTSTRAPS`]).
    pub bootstraps: usize,
    /// Members that answered (best effort): what they hold is taken in, but never in place of a
    /// bootstrap, since members can't be relied on to hold the newest lists.
    pub members: usize,
    pub lists: Vec<openhydra_network::keyset::RevocationList>,
    pub keysets: Vec<openhydra_network::keyset::KeySet>,
    /// The highest secret epoch the swarm's notices name.
    pub epoch: u32,
    pub catalogue: Option<openhydra_network::swarm_blob::SwarmCatalogue>,
}

/// Fix plan I (D5, Sam 3 Dec): a restore waits for this many distinct bootstraps to answer.
/// Members are asked too, best effort, but never count towards it.
pub const MIN_RESTORE_BOOTSTRAPS: usize = 2;

/// Who answered a restore's last attempt.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RestoreHeard {
    pub bootstraps: usize,
    pub members: usize,
    pub at_ms: u64,
}

/// Fix plan I (D5): a restored owner record catches up, once two distinct bootstraps have answered:
/// the newest key sets and lists taken in (keys revoked since the backup kept refused), the secret
/// moved one past the highest epoch seen, the catalogue and the list signed again one past what was
/// seen; then it may sign. For a lost machine, its old keys are revoked and the root rotated. Whether
/// it finished.
pub fn finish_restore(dir: &Path, swarm_public_key: &str, f: &RestoreFindings, now_ms: u64) -> Result<bool, String> {
    if f.bootstraps < MIN_RESTORE_BOOTSTRAPS {
        // Not yet: who answered is kept, for the owner to see why it waits.
        let _lock = SwarmsLock::acquire(dir)?;
        if let Some(mut rec) = read_swarm(dir, swarm_public_key)?.filter(|r| r.role == SwarmRole::Owner && r.restore_pending) {
            rec.restore_heard = Some(RestoreHeard { bootstraps: f.bootstraps, members: f.members, at_ms: now_ms });
            write_swarm(dir, &rec)?;
        }
        return Ok(false);
    }
    {
        let _lock = SwarmsLock::acquire(dir)?;
        let Some(mut rec) = read_swarm(dir, swarm_public_key)? else { return Ok(false) };
        if rec.role != SwarmRole::Owner || !rec.restore_pending {
            return Ok(false);
        }
        let swarm = rec.swarm_public_key.clone();
        let mut sets = f.keysets.clone();
        sets.sort_by_key(|s| s.version);
        for set in &sets {
            let _ = rec.keychain.add(&swarm, set);
        }
        // The root must still be this backup's: one rotated since can't be signed for from here.
        let ours = current_root_secret(&rec)
            .and_then(|s| openhydra_network::membership::keypair_from_secret_hex(s).ok())
            .and_then(|k| keypair_public_hex(&k).ok())
            .unwrap_or_default();
        let current = rec.keychain.view().map(|v| v.current_root).unwrap_or_else(|| swarm.clone());
        if !current.eq_ignore_ascii_case(&ours) {
            rec.publish_problem = "this backup was made before the swarm's root was rotated: restore a newer backup".into();
            write_swarm(dir, &rec)?;
            return Err(rec.publish_problem);
        }
        let view = rec.keychain.view();
        for l in &f.lists {
            let _ = rec.revocations.accept(l, &swarm, view.as_ref());
        }
        for k in rec.revocations.revoked() {
            let k = k.to_ascii_lowercase();
            rec.revoked.insert(k.clone());
            rec.revoked_log.entry(k).or_insert(RevokedEntry { revoked_at: now_ms, max_expiry: 0 });
        }
        if let Some(c) = f.catalogue.as_ref().filter(|c| openhydra_network::swarm_blob::verify_catalogue(c, &swarm, &current).is_ok()) {
            if rec.catalogue.as_ref().is_none_or(|own| c.version >= own.version) {
                rec.catalogue = Some(c.clone());
            }
        }
        // The secret: a new one, one past the highest epoch seen.
        let highest = f.epoch.max(rec.secret_epoch);
        ensure_swarm_secret(&mut rec);
        rotate_secret(&mut rec, now_ms);
        rec.secret_epoch = rec.secret_epoch.max(highest.saturating_add(1));
        rec.restore_pending = false;
        rec.restore_heard = None;
        sign_owner_revocations(&mut rec, now_ms)?;
        if let Some(c) = rec.catalogue.clone() {
            let root = current_root_secret(&rec).cloned().unwrap_or_default();
            let c = openhydra_network::swarm_blob::SwarmCatalogue { version: c.version.saturating_add(1), issued_at_ms: now_ms, ..c };
            rec.catalogue = Some(openhydra_network::swarm_blob::sign_catalogue(c, &root).map_err(|e| e.to_string())?);
        }
        // A lost machine: its keys revoked and the root rotated in the same write that ends the
        // restore (a crash before it leaves the restore pending, its keys still listed, and the next
        // pass does it all again; one after it has done it all). Never a moment that signs with the
        // lost keys still good.
        let lost_keys = std::mem::take(&mut rec.restore_revoke);
        if !lost_keys.is_empty() {
            revoke_in(&mut rec, &lost_keys, now_ms)?;
            rotate_root_in(&mut rec, now_ms)?;
            // The locator key moved with the root: members still on a secret this machine never had
            // learn it under the recovery tag, until every credential issued before now has lapsed.
            let latest = rec.members.iter().filter(|m| m.is_active()).map(|m| m.expires_at).max().unwrap_or(now_ms).max(now_ms);
            rec.recovery_locator_until = latest.saturating_add(RENEW_GRACE_MS);
        }
        rec.publish_problem.clear();
        write_swarm(dir, &rec)?;
    }
    tracing::info!(swarm = %swarm_public_key, "restored swarm caught up; it signs again");
    Ok(true)
}

/// The device `member_public_key` joined as (its statement's hash), or "".
fn device_of_key(rec: &SwarmRecord, member_public_key: &str) -> String {
    rec.members
        .iter()
        .find(|m| m.member_public_key.eq_ignore_ascii_case(member_public_key) && !m.device.is_empty())
        .map(|m| m.device.clone())
        .or_else(|| rec.pending.iter().find(|p| p.request.member_public_key.eq_ignore_ascii_case(member_public_key) && !p.device.is_empty()).map(|p| p.device.clone()))
        .or_else(|| rec.devices.iter().find(|(_, st)| st.holds(member_public_key)).map(|(h, _)| h.clone()))
        .unwrap_or_default()
}

/// Every key of the device `member_public_key` belongs to (itself only when it joined on its own),
/// lower case: approve, deny and revoke act on all of them (fix plan G, D6).
fn device_keys(rec: &SwarmRecord, member_public_key: &str) -> Vec<String> {
    let me = member_public_key.trim().to_ascii_lowercase();
    let device = device_of_key(rec, &me);
    let mut keys: Vec<String> = rec.devices.get(&device).map(|st| st.keys.clone()).unwrap_or_default();
    if !keys.contains(&me) {
        keys.push(me);
    }
    keys
}

/// Drop the statements of devices nothing waits for or holds any more.
fn keep_live_devices(rec: &mut SwarmRecord) {
    let live: BTreeSet<String> = rec.members.iter().map(|m| m.device.clone()).chain(rec.pending.iter().map(|p| p.device.clone())).collect();
    rec.devices.retain(|h, _| live.contains(h));
}

fn approved_reply(rec: &SwarmRecord, credentials: Vec<MembershipCredential>) -> openhydra_network::swarm_enroll::EnrollReply {
    openhydra_network::swarm_enroll::EnrollReply {
        status: openhydra_network::swarm_enroll::EnrollStatus::Approved,
        credentials,
        message: String::new(),
        keychain: (!rec.keychain.sets.is_empty()).then(|| rec.keychain.clone()),
        revocations: rec.revocations.parts.clone(),
        retry_after_s: None,
        results: Vec::new(),
        refusal: None,
    }
}

/// How long a request waits for the owner, and a turned-down key stays turned down.
const PENDING_KEEP_MS: u64 = 7 * 24 * 3600 * 1000;

/// Fix plan I (I5): a restored owner's answer to a member it has no record of, whose credential is
/// the swarm's and not revoked: it was approved after the backup the owner was restored from.
pub const JOINED_AFTER_BACKUP: &str = "this group was restored from a backup made before this device joined; ask the owner for a new invite";

/// Fix plan H (H17): the owner's answer to a renewal while its automatic renewal is off.
pub const AUTO_RENEW_OFF: &str = "the owner has turned off automatic renewal for this group; ask the owner to renew this device";

/// The owner's node (`me`, its peer id) answers an enrollment message (join, poll, renew) from
/// `from_peer` (the peer the connection authenticates).
///
/// Review 2 Dec: a join needs a live invite (no invite: refused, so nobody without one can fill the
/// waiting list); Control is never granted online; a credential waiting to be collected goes only to
/// the peer that asked for it (or the key it is for); a code that approves on its own is used up
/// after its uses; a renewal grants no more than the owner's record of the member says.
///
/// Fix plan G (D6, Sam 2 Dec 2026): a join carries a device statement every key of the device signed
/// (with a hash of the invite's code, never the code) and a proof, made for this node now by the key
/// whose connection carries it. The statement is no older than its invite (less 5 minutes) and no
/// more than 5 minutes ahead; the invite's expiry bounds it. Keys are approved, denied and revoked
/// together, and the reply says key by key what was granted. A renewal with the statement renews
/// every credential of the device, each as its own member record grants.
pub fn handle_enroll(
    dir: &Path,
    wire: openhydra_network::swarm_enroll::EnrollWire,
    me: &str,
    from_peer: &str,
    now_ms: u64,
) -> openhydra_network::swarm_enroll::EnrollReply {
    use openhydra_network::swarm_enroll::{code_hash, EnrollReply, EnrollWire, KeyResult, RefusalKind, STATEMENT_SKEW_MS};
    let Ok(_lock) = SwarmsLock::acquire(dir) else { return EnrollReply::busy("busy; try again shortly", 5) };
    // One answer for "no such swarm", "not yours", "not approved": nothing about what this node owns.
    let not_here = || EnrollReply::refused("not approved");
    let collects = |o: &OutboxEntry| {
        o.requested_by == from_peer
            || openhydra_network::membership::peer_id_of_public_key_hex(&o.credential.member_public_key).is_ok_and(|p| p.to_string() == from_peer)
    };
    let granted = |k: &str| KeyResult { member_public_key: k.to_ascii_lowercase(), granted: true, message: String::new() };
    let declined = |k: &str, why: &str| KeyResult { member_public_key: k.to_ascii_lowercase(), granted: false, message: why.to_string() };
    match wire {
        EnrollWire::Join { requests, roles, statement, proof } => {
            if requests.is_empty() || requests.len() > openhydra_network::swarm_enroll::MAX_JOIN_REQUESTS || roles.len() > requests.len() {
                return EnrollReply::refused("a join carries one to three requests");
            }
            let (Some(st), Some(proof)) = (statement, proof) else {
                return EnrollReply::refused("update OpenHydra to join this swarm: the owner needs this device's keys bound together");
            };
            let swarm = requests[0].swarm_public_key.to_ascii_lowercase();
            if requests.iter().any(|r| !r.swarm_public_key.eq_ignore_ascii_case(&swarm)) || !is_valid_swarm_key(&swarm) || st.swarm_public_key != swarm {
                return not_here();
            }
            // Everything that doesn't depend on this node's swarms first (fix plan J, F28): after the
            // record is read, every refusal that would say "this node owns it" is the one "not
            // approved", so a stranger can't learn which swarms a node owns.
            if st.verify().is_err() {
                return EnrollReply::refused("this device's keys aren't bound together properly");
            }
            if proof.verify(Some(&st), me, from_peer, now_ms).is_err() {
                // Third review (M3): most often a clock off: the device fixes it and asks again.
                return EnrollReply::refused_as("the request isn't from this device, or its clock is more than 5 minutes off", RefusalKind::Clock);
            }
            let mut seen = BTreeSet::new();
            if requests.iter().any(|r| !st.holds(&r.member_public_key) || !seen.insert(r.member_public_key.to_ascii_lowercase())) {
                return EnrollReply::refused("a request for a key the device didn't bind");
            }
            let role_of = |i: usize| roles.get(i).cloned().unwrap_or_else(|| if requests.len() == 1 { "both".into() } else { "consume".into() });
            if (0..requests.len()).any(|i| caps_for_role(&role_of(i)) == 0) {
                return EnrollReply::refused("rig control is granted by the owner by hand, not online");
            }
            for r in &requests {
                if verify_enrollment_request(r).is_err() {
                    return EnrollReply::refused("a request doesn't verify");
                }
            }
            let Ok(Some(mut rec)) = read_swarm(dir, &swarm) else { return not_here() };
            if rec.role != SwarmRole::Owner {
                return not_here();
            }
            if st.keys.iter().any(|k| is_revoked(&rec, k)) {
                return not_here();
            }
            // Already approved and waiting: hand them over (to whoever asked for them), with what
            // was turned down.
            let ready: Vec<MembershipCredential> = rec
                .outbox
                .iter()
                .filter(|o| collects(o) && requests.iter().any(|r| r.member_public_key.eq_ignore_ascii_case(&o.credential.member_public_key)))
                .map(|o| o.credential.clone())
                .collect();
            if !ready.is_empty() && requests.iter().all(|r| !rec.pending.iter().any(|p| p.request.member_public_key.eq_ignore_ascii_case(&r.member_public_key))) {
                let results = requests
                    .iter()
                    .map(|r| {
                        if ready.iter().any(|c| c.member_public_key.eq_ignore_ascii_case(&r.member_public_key)) {
                            granted(&r.member_public_key)
                        } else {
                            declined(&r.member_public_key, "not approved")
                        }
                    })
                    .collect();
                return EnrollReply { results, ..approved_reply(&rec, ready) };
            }
            // The invite, by its code's hash; the statement made for it (fix plan G freshness).
            // No live invite with this code: the same "not approved" (an expired invite shows as such
            // on the joining device, which has its expiry).
            let Some(idx) = rec.invites.iter().position(|i| now_ms < i.expires_at && code_hash(&swarm, &i.code) == st.code_hash) else {
                return not_here();
            };
            // Review 8 Dec (#7): "restoring" only to a caller holding a live invite's code: anyone
            // else gets the one refusal, which says nothing about what this node owns.
            if rec.restore_pending {
                return EnrollReply::busy(RESTORING, 30);
            }
            let inv = rec.invites[idx].clone();
            if st.issued_at > now_ms.saturating_add(STATEMENT_SKEW_MS) || (inv.created_at != 0 && st.issued_at.saturating_add(STATEMENT_SKEW_MS) < inv.created_at) {
                return EnrollReply::refused_as("this request was made before the invite, or this device's clock is far ahead; check its clock and try again", RefusalKind::Clock);
            }
            prune_pending(&mut rec, now_ms);
            rec.denied.retain(|(_, at)| now_ms.saturating_sub(*at) < PENDING_KEEP_MS);
            if st.keys.iter().any(|k| rec.denied.iter().any(|(d, _)| d.eq_ignore_ascii_case(k))) {
                return not_here();
            }
            let device = st.hash();
            rec.devices.insert(device.clone(), st.clone());
            // Review 8 Dec (#8): a key that is a guest, or a member while automatic renewal is off,
            // doesn't get a new pass from the link: the owner decides, as for a hand-approved invite.
            let owner_decides = requests.iter().any(|r| {
                rec.members.iter().any(|m| m.is_active() && m.member_public_key.eq_ignore_ascii_case(&r.member_public_key) && (!m.renewable || !rec.auto_renew))
            });
            if inv.auto_approve && !owner_decides && (inv.max_uses == 0 || inv.uses < inv.max_uses) {
                let ttl = if inv.ttl_secs == 0 { DEFAULT_CREDENTIAL_TTL_SECS } else { inv.ttl_secs };
                let (mut out, mut results) = (Vec::new(), Vec::new());
                for (i, r) in requests.iter().enumerate() {
                    let caps = caps_for_role(&role_of(i)) & inv.caps;
                    if caps == 0 {
                        let why = if role_of(i) == "provide" { "this invite doesn't let the device serve" } else { "this invite doesn't grant that" };
                        results.push(declined(&r.member_public_key, why));
                        continue;
                    }
                    match approve_into(&mut rec, r, caps, ttl, from_peer, &device, None, now_ms) {
                        Ok(c) => {
                            out.push(c);
                            results.push(granted(&r.member_public_key));
                        }
                        Err(e) => return EnrollReply::refused(e),
                    }
                }
                if out.is_empty() {
                    return EnrollReply { results, ..EnrollReply::refused("this invite doesn't grant that") };
                }
                // A single-use invite counts devices, not keys.
                rec.invites[idx].uses += 1;
                keep_live_devices(&mut rec);
                return match write_swarm(dir, &rec) {
                    Ok(()) => EnrollReply { results, ..approved_reply(&rec, out) },
                    Err(_) => EnrollReply::busy("couldn't save; try again", 10),
                };
            }
            // An invite approved by hand: no more devices than it lets in (fix plan J, F45), and a
            // few at a time waiting.
            let already = rec.pending.iter().any(|p| p.device == device);
            if !already {
                // (A used-up invite that approved by itself falls back to the owner: not this.)
                if !inv.auto_approve && inv.max_uses != 0 && inv.uses >= inv.max_uses {
                    return not_here();
                }
                let waiting: BTreeSet<&str> = rec.pending.iter().filter(|p| p.invite == st.code_hash).map(|p| p.device.as_str()).collect();
                if waiting.len() >= MAX_PENDING_PER_INVITE {
                    return EnrollReply::refused_as("too many requests waiting on this invite; ask the owner", RefusalKind::Full);
                }
            }
            for (i, r) in requests.iter().enumerate() {
                if rec.pending.iter().any(|p| p.request.member_public_key.eq_ignore_ascii_case(&r.member_public_key)) {
                    continue;
                }
                if rec.pending.len() >= MAX_PENDING {
                    return EnrollReply::refused_as("too many requests waiting; ask the owner", RefusalKind::Full);
                }
                rec.pending.push(PendingRequest {
                    request: r.clone(),
                    role: role_of(i),
                    received_at: now_ms,
                    code: String::new(),
                    from_peer: from_peer.to_string(),
                    device: device.clone(),
                    invite: st.code_hash.clone(),
                    // Fix plan H (H7): what this invite allows, kept with the request.
                    invite_caps: Some(inv.caps),
                });
            }
            keep_live_devices(&mut rec);
            match write_swarm(dir, &rec) {
                Ok(()) => EnrollReply::pending(),
                Err(_) => EnrollReply::busy("couldn't save; try again", 10),
            }
        }
        EnrollWire::Poll { swarm_public_key, member_keys } => {
            let Ok(Some(rec)) = read_swarm(dir, &swarm_public_key.to_ascii_lowercase()) else { return not_here() };
            if rec.role != SwarmRole::Owner {
                return not_here();
            }
            let ready: Vec<MembershipCredential> = rec
                .outbox
                .iter()
                .filter(|o| collects(o) && member_keys.iter().any(|k| k.eq_ignore_ascii_case(&o.credential.member_public_key)))
                .map(|o| o.credential.clone())
                .collect();
            let waiting = |k: &String| rec.pending.iter().any(|p| p.from_peer == from_peer && p.request.member_public_key.eq_ignore_ascii_case(k));
            if !ready.is_empty() && !member_keys.iter().any(waiting) {
                let results = member_keys
                    .iter()
                    .map(|k| if ready.iter().any(|c| c.member_public_key.eq_ignore_ascii_case(k)) { granted(k) } else { declined(k, "not approved") })
                    .collect();
                return EnrollReply { results, ..approved_reply(&rec, ready) };
            }
            if member_keys.iter().any(waiting) {
                return EnrollReply::pending();
            }
            not_here()
        }
        EnrollWire::Renew { credentials, statement, proof } => {
            if credentials.is_empty() || credentials.len() > openhydra_network::swarm_enroll::MAX_JOIN_REQUESTS {
                return EnrollReply::refused("a renewal carries one to three credentials");
            }
            let Ok(signer) = proof.verify(statement.as_ref(), me, from_peer, now_ms) else {
                return EnrollReply::refused("the renewal isn't this device's, or its clock is more than 5 minutes off");
            };
            match &statement {
                Some(st) if st.verify().is_err() || credentials.iter().any(|c| !st.holds(&c.member_public_key)) => {
                    return EnrollReply::refused("the renewal isn't this device's");
                }
                None if credentials.len() != 1 || !credentials[0].member_public_key.eq_ignore_ascii_case(&signer) => {
                    return EnrollReply::refused("the renewal isn't the member's");
                }
                _ => {}
            }
            let swarm = credentials[0].swarm_public_key.to_ascii_lowercase();
            if credentials.iter().any(|c| !c.swarm_public_key.eq_ignore_ascii_case(&swarm)) || statement.as_ref().is_some_and(|st| st.swarm_public_key != swarm) {
                return not_here();
            }
            let Ok(Some(mut rec)) = read_swarm(dir, &swarm) else { return not_here() };
            if rec.role != SwarmRole::Owner {
                return not_here();
            }
            if rec.restore_pending {
                // Review 8 Dec (#7): "restoring" only to a caller whose credential is this swarm's
                // and not revoked (its key proven above); anyone else gets the one refusal.
                let revoked = rec.all_revoked();
                let belongs = credentials.iter().any(|c| {
                    openhydra_network::membership::verify_credential_as_issued(c, rec.keychain.view().as_ref()).is_ok()
                        && !revoked.iter().any(|k| k.eq_ignore_ascii_case(&c.member_public_key))
                });
                return if belongs { EnrollReply::busy(RESTORING, 30) } else { not_here() };
            }
            let device = statement.as_ref().map(|st| st.hash());
            let (mut out, mut results) = (Vec::new(), Vec::new());
            let mut asked_now = false;
            for credential in &credentials {
                match renew_one(&rec, credential, device.as_deref(), now_ms) {
                    Ok(c) => {
                        if let Some(m) = rec.members.iter_mut().find(|m| m.is_active() && m.member_public_key.eq_ignore_ascii_case(&c.member_public_key)) {
                            m.issued_at = c.issued_at;
                            m.expires_at = c.expires_at;
                            m.renew_asked_at = 0;
                            m.renew_once = false;
                            // A legacy record learns its grant from its first renewal (fix plan J).
                            if m.caps == 0 {
                                m.caps = c.effective_capabilities();
                                if m.claims.is_empty() {
                                    m.claims = MemberClaims::of(&c);
                                }
                            }
                        }
                        results.push(granted(&c.member_public_key));
                        out.push(c);
                    }
                    Err(why) => {
                        // Fix plan H (H17): asked while automatic renewal is off: the owner sees
                        // when (the first ask only: no write at each hourly retry).
                        if why == AUTO_RENEW_OFF {
                            if let Some(m) = rec.members.iter_mut().find(|m| m.is_active() && m.renew_asked_at == 0 && m.member_public_key.eq_ignore_ascii_case(&credential.member_public_key)) {
                                m.renew_asked_at = now_ms.max(1);
                                asked_now = true;
                            }
                        }
                        results.push(declined(&credential.member_public_key, &why));
                    }
                }
            }
            if out.is_empty() {
                if asked_now {
                    if let Err(e) = write_swarm(dir, &rec) {
                        tracing::warn!(%e, "swarm record not saved");
                    }
                }
                let why = results.first().map(|r| r.message.clone()).unwrap_or_default();
                return EnrollReply { results, ..EnrollReply::refused(why) };
            }
            if let Err(e) = write_swarm(dir, &rec) {
            tracing::warn!(%e, "swarm record not saved");
        }
            EnrollReply { results, ..approved_reply(&rec, out) }
        }
    }
}

/// One credential renewed (fix plan C, D6): as it was signed (by a key that could sign it then, a
/// root that has handed over or an issuing key retired or ended since included; never one revoked for
/// cause); still a member, of `device` when renewed as one, not revoked, not long expired; with no
/// more than the owner's record grants now, for the lifetime the record holds, claims as issued.
fn renew_one(rec: &SwarmRecord, credential: &MembershipCredential, device: Option<&str>, now_ms: u64) -> Result<MembershipCredential, String> {
    let no = || "not approved".to_string();
    if openhydra_network::membership::verify_credential_as_issued(credential, rec.keychain.view().as_ref()).is_err() {
        return Err(no());
    }
    if rec.all_revoked().iter().any(|k| k.eq_ignore_ascii_case(&credential.member_public_key)) {
        return Err(no());
    }
    if now_ms > credential.expires_at.saturating_add(RENEW_GRACE_MS) {
        return Err("expired too long ago: ask the owner to approve you again".into());
    }
    let Some(member) = rec.members.iter().find(|m| m.is_active() && m.member_public_key.eq_ignore_ascii_case(&credential.member_public_key)).cloned() else {
        // Fix plan I (I5): a restored owner has no record of a member approved after its backup.
        // Only a caller whose credential is this swarm's (checked above, as issued) and not revoked
        // (above), proven to hold its key (the caller's proof), is told so; everyone else gets the
        // one refusal (fix plan J).
        if rec.restored_at != 0 && !rec.members.iter().any(|m| m.member_public_key.eq_ignore_ascii_case(&credential.member_public_key)) {
            return Err(JOINED_AFTER_BACKUP.into());
        }
        return Err(no());
    };
    if device.is_some_and(|d| member.device != d) {
        return Err(no());
    }
    if !member.renewable {
        return Err("this membership isn't renewed: ask the owner".into());
    }
    // Fix plan H (H17): the owner turned automatic renewal off for the swarm.
    if !rec.auto_renew && !member.renew_once {
        return Err(AUTO_RENEW_OFF.into());
    }
    // No more than the owner's record grants now (review 2 Dec: renewing an older credential brought
    // back rights the owner had since removed).
    let presented = credential.effective_capabilities();
    let caps = if member.caps == 0 { presented } else { presented & member.caps };
    if caps == 0 {
        return Err(no());
    }
    // The lifetime the owner granted (its record), not the presented credential's (N8: a credential
    // cut short at an issuing key's end stayed short through every renewal).
    let life_ms = member.expires_at.saturating_sub(member.issued_at).max(3_600_000);
    let expires_at = now_ms.saturating_add(life_ms);
    // The claims the owner's record holds (fix plan J, F44); a record from before claims were kept
    // (no capabilities recorded either) takes them, and its capabilities, from this first renewal.
    // Review 8 Dec (#2): claims the owner set on the record are never dropped or widened, even on a
    // legacy record's first renewal.
    let claims = if member.caps == 0 && member.claims.is_empty() { MemberClaims::of(credential) } else { member.claims.clone() };
    issue_v3(rec, &credential.member_public_key, &credential.member_openhydra_peer_id, caps, kind_for_caps(caps), now_ms, expires_at)
        .map(|mut c| {
            c.signature.clear();
            claims.apply(&mut c);
            c
        })
        .and_then(|c| sign_as_owner(rec, c, now_ms))
}

/// A member starts joining online with an invite: signed requests for its consumer key and (when
/// given, and different) its provider key, saved for the running node to send. Returns the swarm.
pub fn request_join(
    dir: &Path,
    invite_magnet: &str,
    consumer: &Identity,
    provider: Option<&Identity>,
    control: Option<&Identity>,
    label: &str,
    now_ms: u64,
) -> Result<SwarmView, String> {
    let invite = openhydra_network::swarm_enroll::Invite::from_magnet(invite_magnet).map_err(|e| e.to_string())?;
    invite.verify(now_ms).map_err(|e| format!("invite not valid: {e}"))?;
    let swarm = invite.swarm_public_key.to_ascii_lowercase();
    let req = |id: &Identity| build_enrollment_request(id, &swarm, label, now_ms).map(|e| e.request);
    let mut requests = vec![req(consumer)?];
    let mut roles = vec!["both".to_string()];
    let provider = provider.filter(|p| p.libp2p_peer_id != consumer.libp2p_peer_id);
    if let Some(p) = provider {
        requests.push(req(p)?);
        roles = vec!["consume".into(), "provide".into()];
    }
    // Every key of this device, bound together once (fix plan G, D6): the control key too, though it
    // is granted by hand, so the owner sees one device. The code goes only as a hash.
    let control = control.filter(|c| c.libp2p_peer_id != consumer.libp2p_peer_id && provider.is_none_or(|p| p.libp2p_peer_id != c.libp2p_peer_id));
    let keypairs: Vec<_> = [Some(consumer), provider, control].into_iter().flatten().map(|i| &i.keypair).collect();
    let statement = DeviceStatement::sign(&swarm, &openhydra_network::swarm_enroll::code_hash(&swarm, &invite.code), now_ms, &keypairs).map_err(|e| e.to_string())?;
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = match read_swarm(dir, &swarm)? {
        Some(r) if r.role == SwarmRole::Owner => return Err("this node owns the swarm".into()),
        // Third review (M1): a member asking to join again would stop renewing; it renews.
        Some(r) if holds_live_pass(&r, now_ms) => return Err(ALREADY_IN_GROUP.into()),
        Some(r) => r,
        None => SwarmRecord::new(swarm.clone(), invite.swarm_label.clone(), SwarmRole::Member, now_ms),
    };
    rec.owner_peer_id = invite.owner_peer_id.clone();
    rec.owner_addrs = invite.owner_addrs.clone();
    // Fix plan A: where the owner's nodes say they are, and the other nodes the invite names (good
    // until it expires, or until a locator says otherwise).
    if !invite.locator_key.is_empty() {
        rec.locator_key = Some(invite.locator_key.to_ascii_lowercase());
    }
    for n in &invite.nodes {
        rec.owner_nodes.entry(n.peer_id.clone()).or_insert(OwnerNodeSeen { seq: 0, addrs: n.addrs.clone(), expires_at: invite.expires_at });
    }
    rec.join = Some(PendingJoin {
        requests,
        roles,
        code: String::new(),
        statement: Some(statement.clone()),
        declined: Vec::new(),
        invite_expires_at: invite.expires_at,
        started_at: now_ms,
        last_message: String::new(),
    });
    // Third review (M1): the statement the owner's record of this device holds stays until this
    // join succeeds (it takes over then, in `store_online_credentials`); a first join has none.
    if rec.device_statement.is_none() {
        rec.device_statement = Some(statement);
    }
    rec.declined_keys.clear();
    write_swarm(dir, &rec)?;
    Ok(rec.to_view())
}

/// Third review (M1): `request_join`'s answer when this computer already holds a live pass for the
/// group (shown as it is).
pub const ALREADY_IN_GROUP: &str = "You are already in this group";

/// Whether a member record holds a pass for its swarm that hasn't expired at `now_ms`.
pub fn holds_live_pass(rec: &SwarmRecord, now_ms: u64) -> bool {
    rec.role == SwarmRole::Member && [&rec.credential, &rec.provide_credential, &rec.control_credential].into_iter().flatten().any(|c| now_ms < c.expires_at)
}

/// Third review (M1): a join that has ended (refused for good, its invite expired) on a record that
/// still holds a live pass is dropped, so it neither shows nor stops renewals. A statement that join
/// put in place of the device's (a record from before this fix) goes with it: renewals then go key
/// by key, which the owner's record accepts. Whether it changed the record.
pub fn clear_ended_join(dir: &Path, swarm_public_key: &str, now_ms: u64) -> bool {
    let Ok(_lock) = SwarmsLock::acquire(dir) else { return false };
    let Ok(Some(mut rec)) = read_swarm(dir, swarm_public_key) else { return false };
    let Some(j) = rec.join.as_ref() else { return false };
    if !join_message_ends(&j.last_message) || !holds_live_pass(&rec, now_ms) {
        return false;
    }
    if rec.device_statement.is_some() && rec.device_statement == j.statement {
        rec.device_statement = None;
    }
    rec.join = None;
    write_swarm(dir, &rec).is_ok()
}

/// [`create_invite`] for the app: the owner node is the identity at `owner_identity`.
pub fn create_invite_at(
    dir: &Path,
    swarm_public_key: &str,
    owner_identity: &Path,
    owner_addrs: &[String],
    ttl_ms: u64,
    auto_approve: bool,
    caps: u32,
    now_ms: u64,
) -> Result<String, String> {
    let id = Identity::load_or_create(owner_identity).map_err(|e| format!("load identity: {e}"))?;
    // An invite that lets people in on its own does so once (the app's); one approved by hand, any
    // number of times.
    create_invite(dir, swarm_public_key, &id.libp2p_peer_id.to_string(), owner_addrs, ttl_ms, auto_approve, caps, 0, if auto_approve { 1 } else { HAND_INVITE_USES }, now_ms)
}

/// [`request_join`] for the app: its consumer and provider keys by path.
pub fn request_join_at(dir: &Path, invite: &str, consumer: &Path, provider: Option<&Path>, control: Option<&Path>, label: &str, now_ms: u64) -> Result<SwarmView, String> {
    // The device's keys, readable by this user only (fix plan I, D10), once they exist.
    let restrict = |p: &Path| {
        if p.exists() {
            if let Err(e) = crate::file_access::restrict_to_user(p) {
                tracing::warn!(%e, "identity key not restricted");
            }
        }
    };
    let c = Identity::load_or_create(consumer).map_err(|e| format!("load identity: {e}"))?;
    let p = match provider {
        Some(p) => Some(Identity::load_or_create(p).map_err(|e| format!("load provider identity: {e}"))?),
        None => None,
    };
    let k = match control {
        Some(k) => Some(Identity::load_or_create(k).map_err(|e| format!("load control identity: {e}"))?),
        None => None,
    };
    for path in [Some(consumer), provider, control].into_iter().flatten() {
        restrict(path);
    }
    request_join(dir, invite, &c, p.as_ref(), k.as_ref(), label, now_ms)
}

/// An invite, checked (signed by its swarm, unexpired), for the app to show before joining.
pub fn preview_invite(invite: &str, now_ms: u64) -> Result<openhydra_network::swarm_enroll::Invite, String> {
    let i = openhydra_network::swarm_enroll::Invite::from_magnet(invite).map_err(|e| e.to_string())?;
    i.verify(now_ms).map_err(|e| e.to_string())?;
    Ok(i)
}

/// The addresses to put in an invite, from a node's status (`network`): its relay circuits, its
/// external addresses, and the addresses it listens on that others can reach, LAN ones only when
/// `include_lan` (fix plan A).
pub fn invite_addrs(network: &serde_json::Value, include_lan: bool) -> Vec<String> {
    let list = |k: &str| network[k].as_array().cloned().unwrap_or_default().into_iter().filter_map(|v| v.as_str().map(String::from)).collect::<Vec<_>>();
    openhydra_network::swarm_enroll::reach_addrs(&list("external_addrs"), &list("relay_reservations"), &list("listen_addrs"), include_lan)
}

/// Fix plan A: the addresses for an invite, or why none can be made yet (Sam, 2 Dec 2026). Made when
/// the node is reachable from any network: a relay circuit held, or a public address of its own that
/// AutoNAT confirmed reachable (a VPS, a forwarded port). Otherwise only when the owner asked for LAN
/// addresses and there are some: a link for someone on the same network.
pub fn invite_addrs_checked(network: &serde_json::Value, include_lan: bool) -> Result<Vec<String>, String> {
    let addrs = invite_addrs(network, include_lan);
    if holds_relay_circuit(network) || reachable_directly(network) || (include_lan && !addrs.is_empty()) {
        return Ok(addrs);
    }
    Err(if include_lan {
        "not reachable yet: no relay slot and no local network address; try again in a moment".into()
    } else {
        "not reachable from outside yet: this app is getting a relay slot; try again in a moment, or name this network's local addresses for someone on the same Wi-Fi".into()
    })
}

/// Fix plan A: whether a node's status (`network`) shows it reachable on a public address of its own:
/// AutoNAT confirmed one (the node went to Kademlia server mode, with no Private verdict since) and a
/// public external address is listed. An external address alone isn't enough: UPnP and PCP add
/// candidates before AutoNAT has checked them.
pub fn reachable_directly(network: &serde_json::Value) -> bool {
    let list = |k: &str| network[k].as_array().cloned().unwrap_or_default().into_iter().filter_map(|v| v.as_str().map(String::from)).collect::<Vec<_>>();
    network["kad_server_mode"].as_bool() == Some(true)
        && network["autonat_private"].as_bool() != Some(true)
        && !openhydra_network::swarm_enroll::reach_addrs(&[], &[], &list("external_addrs"), false).is_empty()
}

/// Review 8 Dec (#11): how the owner's node can be reached now, by the rule the invite-maker uses
/// ([`invite_addrs_checked`]): "direct" (a public address of its own, confirmed), "relay" (a relay
/// circuit held), or none.
pub fn reach_how(network: &serde_json::Value) -> Option<&'static str> {
    if reachable_directly(network) {
        Some("direct")
    } else if holds_relay_circuit(network) {
        Some("relay")
    } else {
        None
    }
}

/// Fix plan A: whether a node's status (`network`) shows a relay circuit held: reachable from
/// outside, whatever NAT it is behind.
pub fn holds_relay_circuit(network: &serde_json::Value) -> bool {
    network["relay_reservations"].as_array().is_some_and(|a| !a.is_empty())
}

/// Store credentials an owner returned online (a join's or a renewal's) into the member record:
/// each must be for a key this record asked for or already holds, signed by the swarm. The swarm
/// secret is opened with whichever of `identities` the credential binds. Returns how many were kept.
pub fn store_online_credentials(
    dir: &Path,
    swarm_public_key: &str,
    creds: &[MembershipCredential],
    keychain: Option<&KeyChain>,
    identities: &[&Identity],
    note: &str,
    now_ms: u64,
) -> Result<usize, String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let Some(mut rec) = read_swarm(dir, swarm_public_key)? else { return Ok(0) };
    if rec.role != SwarmRole::Member {
        return Ok(0);
    }
    if let Some(chain) = keychain {
        for set in &chain.sets {
            let _ = rec.keychain.add(swarm_public_key, set);
        }
    }
    let view = rec.keychain.view();
    let asked: Vec<String> = rec
        .join
        .iter()
        .flat_map(|j| j.requests.iter().map(|r| r.member_public_key.to_ascii_lowercase()))
        .chain([&rec.credential, &rec.provide_credential, &rec.control_credential].into_iter().flatten().map(|c| c.member_public_key.to_ascii_lowercase()))
        .collect();
    let mut kept = 0;
    for cred in creds {
        let pk = cred.member_public_key.to_ascii_lowercase();
        if !cred.swarm_public_key.eq_ignore_ascii_case(swarm_public_key) || !asked.contains(&pk) {
            continue;
        }
        if verify_credential_with(cred, now_ms, &Trust { revoked: &BTreeSet::new(), keys: view.as_ref() }).is_err() {
            continue;
        }
        if !cred.sealed_secret.is_empty() && cred.secret_epoch >= rec.secret_epoch {
            if let Some(id) = identities.iter().find(|i| keypair_public_hex(&i.keypair).ok().as_deref() == Some(pk.as_str())) {
                if let Ok(s) = open_sealed_secret(&cred.sealed_secret, cred.secret_epoch, swarm_public_key, &id.keypair) {
                    rec.swarm_secret = Some(hex::encode(s));
                    rec.secret_epoch = cred.secret_epoch;
                }
            }
        }
        let control_only = cred.has_capability(CAP_CONTROL) && !cred.has_capability(CAP_SERVE) && !cred.has_capability(CAP_PROVIDE);
        let provide_only = cred.has_capability(CAP_PROVIDE) && !cred.has_capability(CAP_SERVE);
        if control_only {
            rec.control_credential = Some(cred.clone());
        } else if provide_only {
            rec.provide_credential = Some(cred.clone());
        } else {
            if cred.has_capability(CAP_PROVIDE) {
                rec.provide_credential = Some(cred.clone());
            }
            rec.credential = Some(cred.clone());
        }
        kept += 1;
    }
    if kept > 0 {
        rec.renew_refused_at = 0;
        rec.renew_refused_since = 0;
        rec.renew_refused_reason.clear();
        rec.owner_unreachable_since = 0;
        if rec.secret_epoch >= rec.rekey_to {
            rec.rekey_to = 0;
        }
    }
    if let Some(j) = rec.join.as_mut() {
        let held: Vec<String> = [&rec.credential, &rec.provide_credential, &rec.control_credential]
            .into_iter()
            .flatten()
            .map(|c| c.member_public_key.to_ascii_lowercase())
            .collect();
        let declined: Vec<String> = j.declined.iter().map(|(k, _)| k.to_ascii_lowercase()).collect();
        if j.requests.iter().any(|r| held.contains(&r.member_public_key.to_ascii_lowercase()))
            && j.requests.iter().all(|r| held.contains(&r.member_public_key.to_ascii_lowercase()) || declined.contains(&r.member_public_key.to_ascii_lowercase()))
        {
            rec.declined_keys = j.declined.clone();
            // Third review (M1): the device as this join bound it, now the owner has it.
            if j.statement.is_some() {
                rec.device_statement = j.statement.clone();
            }
            rec.join = None;
        } else if !note.is_empty() {
            j.last_message = note.to_string();
        }
    }
    write_swarm(dir, &rec)?;
    Ok(kept)
}

/// Note what of an owner's lists couldn't be sent (none: everything fit), for its app.
pub fn note_publish_problem(dir: &Path, swarm_public_key: &str, problem: Option<&str>) {
    let Ok(_lock) = SwarmsLock::acquire(dir) else { return };
    let Ok(Some(mut rec)) = read_swarm(dir, swarm_public_key) else { return };
    let now = problem.unwrap_or("");
    if rec.publish_problem != now {
        if !now.is_empty() {
            tracing::warn!(swarm = %swarm_public_key, problem = now, "swarm lists not all sent");
        }
        rec.publish_problem = now.to_string();
        if let Err(e) = write_swarm(dir, &rec) {
            tracing::warn!(%e, "swarm record not saved");
        }
    }
}

/// The join loop's messages after which a join can't go on by itself (review 8 Dec, #12).
pub const JOIN_INVITE_EXPIRED: &str = "this invite has expired; ask the owner for a new one";
pub const JOIN_TOO_OLD: &str = "open the invite again to join: this request was made by an older OpenHydra";
/// Third review (M3): a join refused for a reason that fixes itself (still asking, not ended).
pub const JOIN_CLOCK_OFF: &str = "this device's clock is more than 5 minutes off the owner's; check this device's clock";
pub const JOIN_OWNER_FULL: &str = "the owner has too many requests waiting; asking again later";
/// The prefix of the owner's refusal of a join.
pub const JOIN_REFUSED_PREFIX: &str = "refused: ";

/// Whether a join's last message ends it (it can't go on by itself).
pub fn join_message_ends(message: &str) -> bool {
    message.starts_with(JOIN_REFUSED_PREFIX) || message == JOIN_INVITE_EXPIRED || message == JOIN_TOO_OLD
}

/// Note the owner's answer on a join that isn't done (refused, or still waiting).
pub fn note_join(dir: &Path, swarm_public_key: &str, message: &str) {
    // Third review (L1): the owner's words (in a refusal) cleaned and bounded as a renewal's are; an
    // enrollment reply is at most the registry protocol's 1 MiB message.
    let message: String = message.chars().filter(|c| !c.is_control()).take(REASON_MAX_CHARS).collect();
    let message = message.as_str();
    if let Ok(_lock) = SwarmsLock::acquire(dir) {
        if let Ok(Some(mut rec)) = read_swarm(dir, swarm_public_key) {
            if let Some(j) = rec.join.as_mut() {
                if j.last_message != message {
                    j.last_message = message.to_string();
                    if let Err(e) = write_swarm(dir, &rec) {
            tracing::warn!(%e, "swarm record not saved");
        }
                }
            }
        }
    }
}

/// Record what a member's node learnt from the swarm's blobs: the models providers listed (by
/// provider key) for the pins, providers now revoked dropped from them; and an epoch notice (the
/// secret moved: renew), with the owner's node when the record has none. Returns the pins as kept.
pub fn note_swarm_state(
    dir: &Path,
    swarm_public_key: &str,
    listed: &[(String, String)],
    epoch_notice: Option<(u32, String)>,
) -> BTreeMap<String, BTreeSet<String>> {
    let Ok(_lock) = SwarmsLock::acquire(dir) else { return BTreeMap::new() };
    let Ok(Some(mut rec)) = read_swarm(dir, swarm_public_key) else { return BTreeMap::new() };
    let before = rec.clone();
    for (model, provider) in listed {
        rec.pinned.entry(model.clone()).or_default().insert(provider.to_ascii_lowercase());
    }
    let revoked = rec.all_revoked();
    for providers in rec.pinned.values_mut() {
        providers.retain(|p| !revoked.contains(p));
    }
    rec.pinned.retain(|_, p| !p.is_empty());
    // Pins come only from the catalogue (fix plan D): a name the owner removed is unpinned.
    let catalogue = rec.catalogue.clone();
    rec.pinned.retain(|name, _| catalogue.as_ref().is_some_and(|c| c.entry(name).is_some()));
    if let Some((epoch, owner)) = epoch_notice {
        if epoch > rec.secret_epoch && epoch > rec.rekey_to {
            rec.rekey_to = epoch;
        }
        if rec.owner_peer_id.is_empty() && !owner.is_empty() {
            rec.owner_peer_id = owner;
        }
    }
    if rec != before {
        if let Err(e) = write_swarm(dir, &rec) {
            tracing::warn!(%e, "swarm record not saved");
        }
    }
    rec.pinned
}

/// Longest owner reason kept for the app.
const REASON_MAX_CHARS: usize = 200;

/// Fix plan H (H10/H14): whether a dial for a join or renewal reached one of the owner's nodes.
/// Saved only when that changes (the time it stopped answering, or that it answers again), never
/// at each failed try. Whether the record was written.
pub fn note_owner_reachable(dir: &Path, swarm_public_key: &str, reached: bool, now_ms: u64) -> bool {
    let Ok(_lock) = SwarmsLock::acquire(dir) else { return false };
    let Ok(Some(mut rec)) = read_swarm(dir, swarm_public_key) else { return false };
    if rec.role != SwarmRole::Member || reached == (rec.owner_unreachable_since == 0) {
        return false;
    }
    rec.owner_unreachable_since = if reached { 0 } else { now_ms.max(1) };
    match write_swarm(dir, &rec) {
        Ok(()) => true,
        Err(e) => {
            tracing::warn!(%e, "swarm record not saved");
            false
        }
    }
}

/// A refused renewal, and the owner's reason: retried an hour later.
pub fn note_renew_refused(dir: &Path, swarm_public_key: &str, now_ms: u64, reason: &str) {
    if let Ok(_lock) = SwarmsLock::acquire(dir) {
        if let Ok(Some(mut rec)) = read_swarm(dir, swarm_public_key) {
            if rec.renew_refused_at == 0 || rec.renew_refused_since == 0 {
                rec.renew_refused_since = now_ms;
            }
            rec.renew_refused_at = now_ms;
            rec.renew_refused_reason = reason.chars().filter(|c| !c.is_control()).take(REASON_MAX_CHARS).collect();
            if let Err(e) = write_swarm(dir, &rec) {
            tracing::warn!(%e, "swarm record not saved");
        }
        }
    }
}

/// How long the owner's node stays reachable after the app says it is about to invite.
pub const REACH_WANTED_MS: u64 = 10 * 60 * 1000;

/// Fix plan A: the app is about to invite to `swarm`: its node makes itself reachable now (a relay
/// circuit) for [`REACH_WANTED_MS`], so the invite can name it.
pub fn want_reach(dir: &Path, swarm_public_key: &str, now_ms: u64) -> Result<(), String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut rec = read_swarm(dir, swarm_public_key)?.ok_or_else(|| format!("no swarm {swarm_public_key} on this node"))?;
    if rec.role != SwarmRole::Owner {
        return Err("only the swarm owner invites".into());
    }
    rec.reach_wanted_at = now_ms;
    write_swarm(dir, &rec)
}

/// Fix plan A: whether this node owns a swarm that is active (members not revoked and not expired,
/// an invite still open, or a request waiting): its members must be able to reach it, so it holds a
/// relay reservation and never idles, even as a gateway that only uses models.
pub fn owns_active_swarm(dir: &Path, now_ms: u64) -> bool {
    read_all_swarms(dir).iter().any(|r| {
        r.role == SwarmRole::Owner
            && (now_ms.saturating_sub(r.reach_wanted_at) < REACH_WANTED_MS
                || r.members.iter().any(|m| m.is_active() && now_ms < m.expires_at.saturating_add(RENEW_GRACE_MS))
                || r.invites.iter().any(|i| now_ms < i.expires_at)
                || r.pending.iter().any(|p| now_ms.saturating_sub(p.received_at) < PENDING_KEEP_MS))
    })
}

/// The app asks the running node to try reaching the owner of `swarm` now (all member swarms when
/// `None`): its enrollment back-off starts over (fix plan G: opening the swarm page, or "Try now").
pub fn request_retry_now(dir: &Path, swarm_public_key: Option<&str>, now_ms: u64) -> Result<usize, String> {
    let _lock = SwarmsLock::acquire(dir)?;
    let mut n = 0;
    for mut rec in read_all_swarms(dir) {
        if rec.role != SwarmRole::Member || swarm_public_key.is_some_and(|s| !s.eq_ignore_ascii_case(&rec.swarm_public_key)) {
            continue;
        }
        rec.retry_now_at = now_ms.max(rec.retry_now_at + 1);
        write_swarm(dir, &rec)?;
        n += 1;
    }
    Ok(n)
}

/// Keys of a joining device the owner didn't grant (fix plan G: "approved to use, not to serve"),
/// from the reply's per-key results; the join completes once every key is held or declined.
pub fn note_declined(dir: &Path, swarm_public_key: &str, results: &[openhydra_network::swarm_enroll::KeyResult]) {
    let Ok(_lock) = SwarmsLock::acquire(dir) else { return };
    let Ok(Some(mut rec)) = read_swarm(dir, swarm_public_key) else { return };
    let Some(j) = rec.join.as_mut() else { return };
    for r in results.iter().filter(|r| !r.granted) {
        if j.requests.iter().any(|q| q.member_public_key.eq_ignore_ascii_case(&r.member_public_key)) && !j.declined.iter().any(|(k, _)| k.eq_ignore_ascii_case(&r.member_public_key)) {
            let why: String = r.message.chars().filter(|c| !c.is_control()).take(REASON_MAX_CHARS).collect();
            j.declined.push((r.member_public_key.to_ascii_lowercase(), why));
        }
    }
    if let Err(e) = write_swarm(dir, &rec) {
            tracing::warn!(%e, "swarm record not saved");
        }
}

/// A member's lookup under its tag found something it could read (`readable`) or not. An hour of
/// nothing readable (its tag no longer used: the secret moved on, and further than the owner still
/// sends notices for) and it renews, which brings the current secret (fix plan B, F4).
pub fn note_readable(dir: &Path, swarm_public_key: &str, readable: bool, now_ms: u64) {
    let Ok(_lock) = SwarmsLock::acquire(dir) else { return };
    let Ok(Some(mut rec)) = read_swarm(dir, swarm_public_key) else { return };
    let before = (rec.nothing_since, rec.rekey_to);
    if readable {
        rec.nothing_since = 0;
    } else if rec.nothing_since == 0 {
        rec.nothing_since = now_ms;
    } else if now_ms.saturating_sub(rec.nothing_since) >= 3_600_000 && rec.rekey_to <= rec.secret_epoch {
        rec.rekey_to = rec.secret_epoch.saturating_add(1);
    }
    if (rec.nothing_since, rec.rekey_to) != before {
        if let Err(e) = write_swarm(dir, &rec) {
            tracing::warn!(%e, "swarm record not saved");
        }
    }
}

/// Take key sets and revocation lists fetched for `swarm_public_key` (from a bootstrap or a member)
/// into its record when they verify and are newer: key sets first (a list may be signed by an issuing
/// key they name). Returns whether the record changed.
pub fn apply_fetched_lists(
    dir: &Path,
    swarm_public_key: &str,
    sets: &[openhydra_network::keyset::KeySet],
    lists: &[openhydra_network::keyset::RevocationList],
) -> Result<bool, String> {
    if sets.is_empty() && lists.is_empty() {
        return Ok(false);
    }
    let _lock = SwarmsLock::acquire(dir)?;
    let Some(mut rec) = read_swarm(dir, swarm_public_key)? else { return Ok(false) };
    let mut changed = false;
    let mut sorted: Vec<&openhydra_network::keyset::KeySet> = sets.iter().collect();
    sorted.sort_by_key(|s| s.version);
    for set in sorted {
        if let Ok(true) = rec.keychain.add(swarm_public_key, set) {
            changed = true;
        }
    }
    let view = rec.keychain.view();
    // A held list whose signer the key set no longer trusts gives way (review 2 Dec).
    if rec.revocations.revalidate(swarm_public_key, view.as_ref()) {
        changed = true;
    }
    let mut sorted: Vec<&openhydra_network::keyset::RevocationList> = lists.iter().collect();
    sorted.sort_by_key(|l| (l.version, l.part));
    for list in sorted {
        if let Ok(true) = rec.revocations.accept(list, swarm_public_key, view.as_ref()) {
            changed = true;
        }
    }
    if changed {
        write_swarm(dir, &rec)?;
    }
    Ok(changed)
}

/// Every swarm record in `dir` (best effort: unreadable files skipped).
pub fn read_all_swarms(dir: &Path) -> Vec<SwarmRecord> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
        .filter_map(|p| parse_swarm_file(&p))
        .collect()
}

/// Fix plan A: every peer this node's swarms need to let in (`--allow-swarm-peers`), as of `now_ms`:
/// the members of the swarms it owns ([`owned_member_peer_ids`]); on the owner, the nodes that sent
/// a join still waiting while an invite is open; on a member, the owner's nodes (the one its invite
/// named, and every one with a fresh locator).
pub fn swarm_peer_ids(dir: &Path, now_ms: u64) -> std::collections::HashSet<String> {
    let mut peers = owned_member_peer_ids(dir, now_ms);
    for rec in read_all_swarms(dir) {
        match rec.role {
            SwarmRole::Owner if rec.invites.iter().any(|i| now_ms < i.expires_at) => {
                peers.extend(rec.pending.iter().filter(|p| now_ms.saturating_sub(p.received_at) < PENDING_KEEP_MS && !p.from_peer.is_empty()).map(|p| p.from_peer.clone()));
            }
            SwarmRole::Member => {
                peers.extend(owner_targets(&rec, now_ms).into_iter().map(|(p, _)| p));
            }
            _ => {}
        }
    }
    peers
}

/// The peer ids of every member of a swarm this node owns, as of `now_ms`: approved, not revoked,
/// not expired. These are the peers an owner's credentials let in (`--allow-swarm-peers`). A record
/// that can't be read, or a member key that isn't one, is skipped.
pub fn owned_member_peer_ids(dir: &Path, now_ms: u64) -> std::collections::HashSet<String> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Default::default() };
    let mut peers = std::collections::HashSet::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Some(rec) = parse_swarm_file(&path) else { continue };
        if rec.role != SwarmRole::Owner {
            continue;
        }
        for m in &rec.members {
            if !m.is_active() || now_ms >= m.expires_at || is_revoked(&rec, &m.member_public_key) {
                continue;
            }
            if let Ok(p) = openhydra_network::membership::peer_id_of_public_key_hex(&m.member_public_key) {
                peers.insert(p.to_string());
            }
        }
    }
    peers
}

/// Forget a swarm entirely (owner or member): delete its file. For an owner this destroys the group
/// key, so no further credentials can be issued.
pub fn forget_swarm(dir: &Path, swarm_public_key: &str) -> Result<(), String> {
    let path = swarm_file_path(dir, swarm_public_key)?;
    let _lock = SwarmsLock::acquire(dir)?;
    // Its sibling too (fix plan F): it holds the same secrets.
    let _ = std::fs::remove_file(sibling_path(&path));
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("remove swarm file: {e}")),
    }
}

// ── export envelopes + parse helpers ──

/// `{ credential, magnet }` returned by [`approve_member`] — the owner sends one to the member.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApprovedCredential {
    pub credential: MembershipCredential,
    pub magnet: String,
}

/// `{ request, magnet }` returned by [`build_enrollment_request`] — the member sends one to the owner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrollmentRequestExport {
    pub request: EnrollmentRequest,
    pub magnet: String,
}

/// A previewed credential (verified signature only — expiry/binding reported to the UI, not enforced
/// here) so the member sees who it's from before accepting.
pub fn preview_credential(
    credential_str: &str,
    now_ms: u64,
) -> Result<MembershipCredential, String> {
    let bundle = parse_credential(credential_str)?;
    // Full verify (signature + schema + expiry), with the key sets it came with; no revocation set
    // (member side).
    let chain = openhydra_network::keyset::KeyChain::from_sets(&bundle.credential.swarm_public_key, bundle.keysets);
    let keys = chain.view();
    verify_credential_with(&bundle.credential, now_ms, &Trust { revoked: &BTreeSet::new(), keys: keys.as_ref() })
        .map(|v| v.credential)
        .map_err(|e| e.to_string())
}

/// Fix plan H (H3): what a pass bundle holds, for the member to check before adding it: every pass
/// verified exactly as [`preview_credential`] verifies a bare one.
#[derive(Debug, Clone, Serialize)]
pub struct PassBundlePreview {
    pub bundled: bool,
    pub swarm_public_key: String,
    pub swarm_label: String,
    /// The group key's fingerprint.
    pub fingerprint: String,
    /// When the first of its passes expires (ms).
    pub expires_at: u64,
    /// What its passes allow together: "member" (use and serve), "consume", "provide", or "" (rig
    /// control only); and the capability bits.
    pub grant: String,
    pub capabilities: u32,
    /// Whether one of them is for rig control.
    pub control: bool,
    pub roles: Vec<String>,
    pub passes: Vec<PassPreview>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PassPreview {
    pub role: String,
    pub member_public_key: String,
    pub capabilities: u32,
    pub issued_at: u64,
    pub expires_at: u64,
}

/// Read a pass bundle and verify each pass as a bare one is (signature, schema, expiry, with the key
/// sets it carries); one carrying passes for different groups is refused when read.
pub fn preview_pass_bundle(s: &str, now_ms: u64) -> Result<PassBundlePreview, String> {
    let b = openhydra_network::swarm_enroll::PassBundle::from_magnet(s).map_err(|e| e.to_string())?;
    let mut passes = Vec::new();
    for ((role, code), p) in b.single_codes().map_err(|e| e.to_string())?.into_iter().zip(&b.passes) {
        let c = preview_credential(&code, now_ms).map_err(|e| format!("the {role} pass: {e}"))?;
        if !c.swarm_public_key.eq_ignore_ascii_case(&b.passes[0].credential.swarm_public_key) || c != p.credential {
            return Err("this pass code holds passes for different groups".into());
        }
        passes.push(PassPreview { role, member_public_key: c.member_public_key.to_ascii_lowercase(), capabilities: c.effective_capabilities(), issued_at: c.issued_at, expires_at: c.expires_at });
    }
    let first = &b.passes[0].credential;
    let caps = passes.iter().fold(0, |a, p| a | p.capabilities);
    Ok(PassBundlePreview {
        bundled: true,
        swarm_public_key: first.swarm_public_key.to_ascii_lowercase(),
        swarm_label: first.swarm_label.clone(),
        fingerprint: key_fingerprint(&first.swarm_public_key),
        expires_at: passes.iter().map(|p| p.expires_at).min().unwrap_or(0),
        grant: grant_name(caps).to_string(),
        capabilities: caps,
        control: caps & CAP_CONTROL != 0,
        roles: passes.iter().map(|p| p.role.clone()).collect(),
        passes,
    })
}

/// A previewed enrollment request (verified member signature) so the owner sees who's asking + the
/// fingerprint to confirm out-of-band before approving.
pub fn preview_enrollment_request(request_str: &str) -> Result<EnrollmentRequest, String> {
    let req = parse_enrollment_request(request_str)?;
    verify_enrollment_request(&req).map(|v| v.request).map_err(|e| e.to_string())
}

/// Cap on a pasted enrollment request / credential (review #5: parity with the M2 card file cap). A
/// real artifact is a few hundred bytes; this bounds the work a hostile self-signed paste can force
/// on preview/approve before the per-field bounds in the crypto core apply.
const MAX_ARTIFACT_BYTES: usize = 64 * 1024;

fn parse_enrollment_request(s: &str) -> Result<EnrollmentRequest, String> {
    let t = s.trim();
    if t.len() > MAX_ARTIFACT_BYTES {
        return Err(format!("enrollment request too large (> {MAX_ARTIFACT_BYTES} bytes)"));
    }
    if t.starts_with("openhydra:enroll:") {
        EnrollmentRequest::from_magnet(t).map_err(|e| e.to_string())
    } else {
        EnrollmentRequest::from_json(t).map_err(|e| e.to_string())
    }
}

fn parse_credential(s: &str) -> Result<openhydra_network::membership::CredentialBundle, String> {
    let t = s.trim();
    if t.len() > MAX_ARTIFACT_BYTES {
        return Err(format!("credential too large (> {MAX_ARTIFACT_BYTES} bytes)"));
    }
    if t.starts_with("openhydra:cred") {
        openhydra_network::membership::CredentialBundle::from_magnet(t).map_err(|e| e.to_string())
    } else {
        MembershipCredential::from_json(t)
            .map(|credential| openhydra_network::membership::CredentialBundle { credential, keysets: Vec::new() })
            .map_err(|e| e.to_string())
    }
}

/// The membership schema version this build writes (surfaced for diagnostics/UI).
pub fn schema_version() -> u32 {
    MEMBERSHIP_SCHEMA_VERSION
}

/// A cheap freshness signature of the swarms directory: for each `*.json`, its name, byte length, and
/// mtime, sorted. Used to invalidate the hot-reload caches. More robust than a bare directory mtime
/// (M4 review MED): it survives a filesystem where `modified()` returns `None` (per-file length still
/// changes on a rewrite) and a coarse-granularity mtime clock (a `revoke_member` grows the revoked
/// set, so the owner file's byte length changes even within the same second). Recomputed per call —
/// a handful of `stat`s on a tiny directory; the expensive JSON parse still runs only on a change.
type DirSig = Vec<(String, u64, Option<SystemTime>)>;

fn swarms_dir_signature(dir: &Path) -> DirSig {
    let mut sig = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) != Some("json") {
                continue;
            }
            if let (Some(name), Ok(meta)) =
                (p.file_name().and_then(|n| n.to_str()).map(String::from), e.metadata())
            {
                sig.push((name, meta.len(), meta.modified().ok()));
            }
        }
    }
    sig.sort();
    sig
}

// ── M4-base: consumer-side credential store ──
//
// The member/consumer counterpart to [`SwarmAuthorizer`]: a hot-reloaded set of the credentials THIS
// node holds (from member swarm records), so the consumer can attach one to a serve request to reach
// a provider's private model. Selection is intentionally simple for v1 (the first still-valid
// credential) — the common case is a single swarm; per-provider credential matching for multi-swarm
// membership is a follow-up.

#[derive(Default)]
struct CredCache {
    sig: Option<DirSig>,
    creds: Vec<MembershipCredential>,
    /// The folder holds an owner record: this node created a swarm.
    owns: bool,
}

/// Hot-reloaded set of the membership credentials this node holds (member records). Rescans the
/// swarms directory only when its mtime changes.
pub struct CredentialStore {
    dir: PathBuf,
    cache: Mutex<CredCache>,
}

impl CredentialStore {
    pub fn new(dir: PathBuf) -> Arc<Self> {
        Arc::new(Self { dir, cache: Mutex::new(CredCache::default()) })
    }

    fn refresh(&self) {
        let sig = swarms_dir_signature(&self.dir);
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if c.sig.as_ref() == Some(&sig) {
            return;
        }
        let mut creds = Vec::new();
        let mut owns = false;
        if let Ok(entries) = std::fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("json") {
                    continue;
                }
                if let Ok(s) = std::fs::read_to_string(&path) {
                    if let Ok(rec) = parse_swarm_text(&path, &s) {
                        owns |= rec.role == SwarmRole::Owner;
                        if let Some(cred) = rec.credential {
                            creds.push(cred);
                        }
                    }
                }
            }
        }
        c.creds = creds;
        c.owns = owns;
        c.sig = Some(sig);
    }

    /// Whether this node is in a private swarm: it owns one (it created it; the app keeps owner
    /// records in the same folder) or holds a membership credential for one, live or expired. An
    /// expired credential still counts until the user leaves the swarm: otherwise `auto` would
    /// silently go public the moment it lapsed (audit 11 Nov, finding 7).
    pub fn in_a_swarm(&self) -> bool {
        self.refresh();
        let c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        c.owns || !c.creds.is_empty()
    }

    /// In a swarm only through credentials that have all expired (owns none): the swarm's models
    /// can't be used until the owner renews one.
    pub fn only_expired_credentials(&self, now_ms: u64) -> bool {
        self.refresh();
        let c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        !c.owns && !c.creds.is_empty() && c.creds.iter().all(|cr| now_ms >= cr.expires_at)
    }

    /// The best membership credential to present right now — the first that hasn't expired. `None`
    /// when this node holds no live credential (the common public-only case).
    pub fn credential_for(&self, now_ms: u64) -> Option<MembershipCredential> {
        self.refresh();
        let c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        c.creds.iter().find(|cr| now_ms < cr.expires_at).cloned()
    }

    /// The live credential for a SPECIFIC swarm (hex group public key) — used when a private card
    /// names the swarm its provider gates on, so a multi-swarm member presents the RIGHT credential.
    /// `None` if we hold no live credential for that swarm.
    pub fn credential_for_swarm(&self, swarm_public_key: &str, now_ms: u64) -> Option<MembershipCredential> {
        self.refresh();
        let c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        c.creds
            .iter()
            .find(|cr| now_ms < cr.expires_at && cr.swarm_public_key == swarm_public_key)
            .cloned()
    }
}

// ── M4-base: owner-side serve-gate authorizer ──
//
// The provider consults this before serving a `Private`-scope model. It authorizes a credential ONLY
// against swarms THIS node OWNS — the owner holds the revocation set, so revocation is enforced where
// it's authoritative (M3 review guardrail: a non-owner verifying membership runs against an empty
// revoked set and would admit a revoked member). Trust binds to `member_public_key` → its libp2p peer
// id, checked against the live connection's authenticated peer id (never the self-asserted
// `member_openhydra_peer_id`, guardrail #4).

/// Why a serve request was refused at the swarm gate. Distinct variants so the provider can surface a
/// precise error and bump the right counter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthzError {
    /// A `Private` model was requested but the request carried no membership credential.
    NoCredential,
    /// The credential is for a swarm this provider does not own (so it can't vouch for or revoke it).
    UnknownSwarm(String),
    /// The credential failed verification against the owned swarm (bad signature, revoked, expired).
    NotAuthorized(MembershipError),
    /// The credential is valid but authorises a different identity than the connecting peer.
    WrongPeer { credential_peer: String, connection_peer: String },
    /// The credential is valid + bound to the peer, but lacks the capability this action needs
    /// (M5): e.g. a serve-only credential trying to issue a remote-control command, or a
    /// control-only credential trying to consume. `need`/`have` are the capability bitmasks.
    MissingCapability { need: u32, have: u32 },
}

impl std::fmt::Display for AuthzError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AuthzError::NoCredential => {
                write!(f, "this model is private — a swarm membership credential is required")
            }
            AuthzError::UnknownSwarm(pk) => {
                write!(f, "not authorised: credential is for a swarm this provider does not own ({pk})")
            }
            AuthzError::NotAuthorized(e) => write!(f, "not authorised for this swarm: {e}"),
            AuthzError::WrongPeer { credential_peer, connection_peer } => write!(
                f,
                "credential authorises {credential_peer} but the request came from {connection_peer}"
            ),
            AuthzError::MissingCapability { need, have } => write!(
                f,
                "credential lacks the required capability (need {need:#x}, have {have:#x})"
            ),
        }
    }
}
impl std::error::Error for AuthzError {}

/// A successful gate pass — the member + swarm that authorised this serve (for logging + the
/// self-serve-like credit flag).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizedServe {
    pub swarm_public_key: String,
    pub member_public_key: String,
    /// The swarm is this node's own (else it serves it through a Provide credential: then only the
    /// models bound to that swarm explicitly, never an unbound Private model).
    pub owned: bool,
}

/// A swarm this node verifies credentials for: one it owns, or one it holds a Provide credential
/// for (private swarms v2: members' providers serve the swarm too). Both carry what a check needs.
struct OwnedSwarm {
    revoked: BTreeSet<String>,
    keys: Option<openhydra_network::keyset::KeySetView>,
    owned: bool,
    /// The lowest credential schema served here: the key set's, or (fix plan B) the one our own
    /// Provide credential carries, whichever is higher.
    min_schema: u32,
}

#[derive(Default)]
struct AuthCache {
    /// The directory signature last scanned (see [`swarms_dir_signature`]). Reloaded whenever it
    /// changes — robust for a security-critical set (a revoked member must stop being served
    /// promptly) where a bare directory mtime could go stale.
    sig: Option<DirSig>,
    /// Owned swarms indexed by group public key. Only OWNER records (which carry the revoked set).
    owned: BTreeMap<String, OwnedSwarm>,
}

/// Hot-reloaded index of the swarms THIS node owns, used to gate `Private` serves. Rescans the swarms
/// directory only when its mtime changes, so the steady-state serve path is a cheap `stat`.
pub struct SwarmAuthorizer {
    dir: PathBuf,
    cache: Mutex<AuthCache>,
}

impl SwarmAuthorizer {
    pub fn new(dir: PathBuf) -> Arc<Self> {
        Arc::new(Self { dir, cache: Mutex::new(AuthCache::default()) })
    }

    /// Reload the owned-swarm index iff the directory changed (or was never loaded). Best-effort: an
    /// unreadable dir/file is skipped, never errors the serve path. Poison-tolerant.
    fn refresh(&self) {
        let sig = swarms_dir_signature(&self.dir);
        let mut c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if c.sig.as_ref() == Some(&sig) {
            return;
        }
        let mut owned = BTreeMap::new();
        if let Ok(entries) = std::fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("json") {
                    continue;
                }
                if let Ok(s) = std::fs::read_to_string(&path) {
                    if let Ok(rec) = parse_swarm_text(&path, &s) {
                        // Owned, or held with Provide: the swarm's root is trusted here. A member's
                        // provider checks against the newest signed revocation list it has (the
                        // owner's own set too, for an owner).
                        let trusted = rec.role == SwarmRole::Owner || rec.provide_capable_credential().is_some();
                        if trusted {
                            let keys = rec.keychain.view();
                            // Schema 3 at least for every private swarm (fix plan F, D3: 0.3.25's
                            // credentials aren't accepted; its members update and join again).
                            let min_schema = keys
                                .as_ref()
                                .map_or(0, |k| k.min_credential_schema)
                                .max(rec.provide_credential.as_ref().map_or(0, |c| c.min_peer_schema))
                                .max(openhydra_network::membership::CRED_SCHEMA_CLAIMS);
                            owned.insert(
                                rec.swarm_public_key.clone(),
                                OwnedSwarm { revoked: rec.all_revoked(), keys, owned: rec.role == SwarmRole::Owner, min_schema },
                            );
                        }
                    }
                }
            }
        }
        c.owned = owned;
        c.sig = Some(sig);
    }

    /// Shared gate: the credential must be for a swarm we own, verify (signature + not-revoked +
    /// unexpired) against that swarm's revocation set, grant `required_cap`, and its bound member key
    /// must derive exactly `connection_peer_id` (the libp2p-authenticated sender). Returns
    /// `(swarm_public_key, member_public_key)`. The capability check is what separates a serve grant
    /// from a control grant — least-privilege, so a serve-only credential can never remote-control a
    /// rig (and a control-only credential can never consume).
    fn authorize_capability(
        &self,
        credential: Option<&MembershipCredential>,
        connection_peer_id: &str,
        required_cap: u32,
        now_ms: u64,
    ) -> Result<(String, String, bool), AuthzError> {
        let cred = credential.ok_or(AuthzError::NoCredential)?;
        self.refresh();
        let c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let owned = c
            .owned
            .get(&cred.swarm_public_key)
            .ok_or_else(|| AuthzError::UnknownSwarm(cred.swarm_public_key.clone()))?;
        // Verify against the swarm's revocations and key set.
        verify_credential_with(cred, now_ms, &Trust { revoked: &owned.revoked, keys: owned.keys.as_ref() })
            .map_err(AuthzError::NotAuthorized)?;
        if cred.schema_version < owned.min_schema {
            return Err(AuthzError::NotAuthorized(MembershipError::SchemaTooOld { min: owned.min_schema, found: cred.schema_version }));
        }
        // Least-privilege: the credential must actually grant the capability for this action.
        if !cred.has_capability(required_cap) {
            return Err(AuthzError::MissingCapability { need: required_cap, have: cred.capabilities });
        }
        // Bind to the live connection: the credential's member key must derive the sender's peer id.
        let member_peer = credential_member_peer_id(cred)
            .map_err(AuthzError::NotAuthorized)?
            .to_string();
        if member_peer != connection_peer_id {
            return Err(AuthzError::WrongPeer {
                credential_peer: member_peer,
                connection_peer: connection_peer_id.to_string(),
            });
        }
        Ok((cred.swarm_public_key.clone(), cred.member_public_key.clone(), owned.owned))
    }

    /// Authorize a serve of a `Private` model — requires [`CAP_SERVE`] (M4 gate, now capability-gated
    /// so a control-only credential can't consume).
    pub fn authorize(
        &self,
        credential: Option<&MembershipCredential>,
        connection_peer_id: &str,
        now_ms: u64,
    ) -> Result<AuthorizedServe, AuthzError> {
        let (swarm_public_key, member_public_key, owned) =
            self.authorize_capability(credential, connection_peer_id, CAP_SERVE, now_ms)?;
        Ok(AuthorizedServe { swarm_public_key, member_public_key, owned })
    }

    /// Authorize a remote-control command (M5 `REMOTE_SCOPE_SET`) — requires [`CAP_CONTROL`]. The
    /// same owner-authoritative verification + connection binding as a serve, but gated on the control
    /// capability the owner must have explicitly issued.
    pub fn authorize_control(
        &self,
        credential: Option<&MembershipCredential>,
        connection_peer_id: &str,
        now_ms: u64,
    ) -> Result<AuthorizedControl, AuthzError> {
        let (swarm_public_key, member_public_key, owned) =
            self.authorize_capability(credential, connection_peer_id, CAP_CONTROL, now_ms)?;
        // Rig control is the owner's to grant for its own rigs: a member's provider doesn't take
        // control commands from other members.
        if !owned {
            return Err(AuthzError::UnknownSwarm(swarm_public_key));
        }
        Ok(AuthorizedControl { swarm_public_key, member_public_key })
    }
}

/// A successful control-authz pass (M5) — the member + swarm authorised to issue a rig-control
/// command to this owner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizedControl {
    pub swarm_public_key: String,
    pub member_public_key: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use openhydra_network::membership::verify_credential;

    fn an_identity() -> Identity {
        let dir = tempfile::tempdir().unwrap();
        Identity::load_or_create(&dir.path().join("id.key")).unwrap()
    }

    fn our_pk(id: &Identity) -> String {
        keypair_public_hex(&id.keypair).unwrap()
    }

    const HOUR: u64 = 3600;

    #[test]
    fn the_members_an_owner_lets_in_and_a_revocation_in_capitals_counts() {
        let dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(dir.path(), "Team", 1_000).unwrap();
        let member = an_identity();
        let req = build_enrollment_request(&member, &swarm.swarm_public_key, "m", 1_000).unwrap();
        approve_member(dir.path(), &swarm.swarm_public_key, &req.magnet, "m", HOUR, 1_000).unwrap();
        let peer = member.libp2p_peer_id.to_string();
        assert!(owned_member_peer_ids(dir.path(), 2_000).contains(&peer), "an approved member is let in");
        assert!(owned_member_peer_ids(dir.path(), 1_000 + HOUR * 1000 + 1).is_empty(), "an expired one isn't");
        // A swarm this node is only a member of lends nobody entry.
        let other = tempfile::tempdir().unwrap();
        assert!(owned_member_peer_ids(other.path(), 2_000).is_empty());
        // Revoked with the key typed in capitals: it counts, and the member is out.
        revoke_member(dir.path(), &swarm.swarm_public_key, &our_pk(&member).to_ascii_uppercase()).unwrap();
        assert!(!owned_member_peer_ids(dir.path(), 2_000).contains(&peer));
        // And it can't come back with a fresh request.
        let again = build_enrollment_request(&member, &swarm.swarm_public_key, "m", 3_000).unwrap();
        assert!(approve_member(dir.path(), &swarm.swarm_public_key, &again.magnet, "m", HOUR, 3_000).is_err());
        // A key that isn't one is refused rather than "revoked".
        assert!(revoke_member(dir.path(), &swarm.swarm_public_key, "not-a-key").is_err());
    }

    #[test]
    fn create_swarm_persists_owner_record_and_view_hides_secret() {
        let dir = tempfile::tempdir().unwrap();
        let view = create_swarm(dir.path(), "Home rig", 1_000).unwrap();
        assert_eq!(view.role, SwarmRole::Owner);
        assert!(is_valid_swarm_key(&view.swarm_public_key));
        assert_eq!(view.fingerprint.len(), 19);
        // The on-disk record has the secret; the file is 0600.
        let rec = read_swarm(dir.path(), &view.swarm_public_key).unwrap().unwrap();
        assert!(rec.group_secret_key.is_some());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let path = swarm_file_path(dir.path(), &view.swarm_public_key).unwrap();
            let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "owner swarm file must be private");
        }
        // list_swarms returns the redacted view — serialize it and assert no secret leaks.
        let views = list_swarms(dir.path()).unwrap();
        let json = serde_json::to_string(&views).unwrap();
        assert!(!json.contains(rec.group_secret_key.as_ref().unwrap()), "secret leaked into view");
    }

    #[test]
    fn full_enroll_approve_accept_round_trip() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member_dir = tempfile::tempdir().unwrap();
        let member = an_identity();

        // Owner creates a swarm.
        let swarm = create_swarm(owner_dir.path(), "Home rig", 1_000).unwrap();
        // Member builds an enrollment request naming that swarm.
        let req = build_enrollment_request(&member, &swarm.swarm_public_key, "Sam's MacBook", 2_000).unwrap();
        // Owner approves it → credential.
        let approved = approve_member(
            owner_dir.path(),
            &swarm.swarm_public_key,
            &req.magnet,
            "Sam's MacBook",
            24 * HOUR,
            3_000,
        )
        .unwrap();
        assert_eq!(approved.credential.member_public_key, our_pk(&member));
        // Owner now lists one member.
        let owner_view = &list_swarms(owner_dir.path()).unwrap()[0];
        assert_eq!(owner_view.member_count, 1);
        assert_eq!(owner_view.members[0].label, "Sam's MacBook");

        // Member accepts the credential (bound to its own key) → member record.
        let mview = accept_credential(member_dir.path(), &member, &approved.magnet, "", 4_000).unwrap();
        assert_eq!(mview.role, SwarmRole::Member);
        assert_eq!(mview.swarm_public_key, swarm.swarm_public_key);
        assert_eq!(mview.label, "Home rig", "falls back to the swarm label on the credential");
        assert!(mview.credential_expires_at.unwrap() > 4_000);
    }

    #[test]
    fn a_credential_minted_for_someone_else_is_refused_on_accept() {
        let owner_dir = tempfile::tempdir().unwrap();
        let attacker_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        let attacker = an_identity();
        let swarm = create_swarm(owner_dir.path(), "Home rig", 1_000).unwrap();
        let req = build_enrollment_request(&member, &swarm.swarm_public_key, "member", 2_000).unwrap();
        let approved =
            approve_member(owner_dir.path(), &swarm.swarm_public_key, &req.magnet, "member", HOUR, 3_000)
                .unwrap();
        // The attacker tries to accept the member's credential as their own → member-mismatch refusal.
        let err = accept_credential(attacker_dir.path(), &attacker, &approved.magnet, "", 4_000).unwrap_err();
        assert!(err.contains("not valid for this node"), "got: {err}");
    }

    #[test]
    fn approving_into_the_wrong_swarm_is_refused() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        let swarm_a = create_swarm(owner_dir.path(), "A", 1_000).unwrap();
        let _swarm_b = create_swarm(owner_dir.path(), "B", 1_000).unwrap();
        // Request explicitly names swarm A.
        let req = build_enrollment_request(&member, &swarm_a.swarm_public_key, "m", 2_000).unwrap();
        // But we try to approve it under a different existing swarm's key.
        let other_key = list_swarms(owner_dir.path())
            .unwrap()
            .into_iter()
            .find(|v| v.swarm_public_key != swarm_a.swarm_public_key)
            .unwrap()
            .swarm_public_key;
        let err =
            approve_member(owner_dir.path(), &other_key, &req.magnet, "m", HOUR, 3_000).unwrap_err();
        assert!(err.contains("different swarm"), "got: {err}");
    }

    #[test]
    fn revoked_member_credential_fails_owner_side_verification() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        let swarm = create_swarm(owner_dir.path(), "Home rig", 1_000).unwrap();
        let req = build_enrollment_request(&member, &swarm.swarm_public_key, "m", 2_000).unwrap();
        let approved =
            approve_member(owner_dir.path(), &swarm.swarm_public_key, &req.magnet, "m", HOUR, 3_000).unwrap();
        // Revoke.
        revoke_member(owner_dir.path(), &swarm.swarm_public_key, &our_pk(&member)).unwrap();
        let rec = read_swarm(owner_dir.path(), &swarm.swarm_public_key).unwrap().unwrap();
        assert!(rec.members.iter().all(|m| !m.is_active()), "revoked member no longer an active member");
        // The credential no longer verifies against the owner's revocation set.
        let err = verify_credential(&approved.credential, 3_500, &rec.revoked).unwrap_err();
        assert!(matches!(err, openhydra_network::membership::MembershipError::Revoked(_)));
    }

    /// Fix plan B (Sam, 2 Dec 2026): revoking marks the member's record, it doesn't delete it; the
    /// owner lists it as revoked, and everything that refused the member still does.
    #[test]
    fn a_revoked_members_record_is_kept_marked_and_still_refused() {
        use openhydra_network::swarm_enroll::{sign_renew, EnrollStatus};
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let t = now_unix_ms();
        let (gone, stays) = (an_identity(), an_identity());
        let approve = |who: &Identity, label: &str| {
            let req = build_enrollment_request(who, &swarm, label, t).unwrap();
            (approve_member(owner.path(), &swarm, &req.magnet, label, 24 * HOUR, t).unwrap().credential, req)
        };
        let (cred, req) = approve(&gone, "laptop");
        approve(&stays, "desktop");
        assert_eq!(owned_member_peer_ids(owner.path(), t + 1).len(), 2);

        revoke_member(owner.path(), &swarm, &our_pk(&gone)).unwrap();
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        // Kept, marked, with what the owner granted.
        let kept = rec.members.iter().find(|m| m.member_public_key == our_pk(&gone)).expect("the record is kept");
        assert!(!kept.is_active() && kept.revoked_at >= t);
        assert_eq!((kept.label.as_str(), kept.expires_at), ("laptop", cred.expires_at));
        assert_eq!(rec.members.len(), 2);
        // Listed apart: not a member, a revoked one.
        let view = rec.to_view();
        assert_eq!((view.member_count, view.members.len()), (1, 1));
        assert_eq!(view.members[0].label, "desktop");
        assert_eq!(view.revoked_members.len(), 1);
        assert_eq!(view.revoked_members[0].revoked_at, Some(kept.revoked_at));
        // Revoking again changes nothing (the first time stays).
        revoke_member(owner.path(), &swarm, &our_pk(&gone)).unwrap();
        let again = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert_eq!(again.members, rec.members);

        // Still refused everywhere. A provider holding the owner's published list:
        let listed = rec.all_revoked();
        let none_keys = rec.keychain.view();
        assert!(verify_credential_with(&cred, t + 2, &Trust { revoked: &listed, keys: none_keys.as_ref() }).is_err());
        // The owner's node: no renewal, no re-approval, not let in as a member's peer.
        let r = handle_enroll(owner.path(), sign_renew(cred.clone(), "owner-node", t + 3, &gone.keypair).unwrap(), "owner-node", &gone.libp2p_peer_id.to_string(), t + 3);
        assert_eq!(r.status, EnrollStatus::Refused, "{}", r.message);
        assert!(approve_member(owner.path(), &swarm, &req.magnet, "laptop", HOUR, t + 4).is_err());
        let peers = owned_member_peer_ids(owner.path(), t + 5);
        assert_eq!(peers.len(), 1);
        assert!(!peers.contains(&openhydra_network::membership::peer_id_of_public_key_hex(&our_pk(&gone)).unwrap().to_string()));
        // The secret moved, and the next move's keep-time counts only members still in.
        assert_eq!(rec.secret_epoch, 2);

        // A record written before the mark existed reads as a member; a marked one round-trips.
        let mut old = serde_json::to_value(&rec.members[1]).unwrap();
        old.as_object_mut().unwrap().remove("revoked_at");
        assert!(serde_json::from_value::<MemberRecord>(old).unwrap().is_active());
        let back: MemberRecord = serde_json::from_str(&serde_json::to_string(kept).unwrap()).unwrap();
        assert_eq!(&back, kept);
    }

    #[test]
    fn re_approval_refreshes_rather_than_duplicates_a_member() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        let swarm = create_swarm(owner_dir.path(), "Home rig", 1_000).unwrap();
        let req = build_enrollment_request(&member, &swarm.swarm_public_key, "m", 2_000).unwrap();
        approve_member(owner_dir.path(), &swarm.swarm_public_key, &req.magnet, "first", HOUR, 3_000).unwrap();
        approve_member(owner_dir.path(), &swarm.swarm_public_key, &req.magnet, "second", HOUR, 4_000).unwrap();
        let view = &list_swarms(owner_dir.path()).unwrap()[0];
        assert_eq!(view.member_count, 1, "same key re-approved → one entry");
        assert_eq!(view.members[0].label, "second", "label refreshed");
    }

    #[test]
    fn a_member_cannot_approve_or_revoke() {
        let member_dir = tempfile::tempdir().unwrap();
        let owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        let swarm = create_swarm(owner_dir.path(), "Home rig", 1_000).unwrap();
        let req = build_enrollment_request(&member, &swarm.swarm_public_key, "m", 2_000).unwrap();
        let approved =
            approve_member(owner_dir.path(), &swarm.swarm_public_key, &req.magnet, "m", HOUR, 3_000).unwrap();
        accept_credential(member_dir.path(), &member, &approved.magnet, "", 4_000).unwrap();
        // The member holds a MEMBER record for this swarm; approving/revoking on it must be refused.
        let err = revoke_member(member_dir.path(), &swarm.swarm_public_key, "deadbeef").unwrap_err();
        assert!(err.contains("owner"), "got: {err}");
    }

    #[test]
    fn forget_swarm_removes_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(dir.path(), "Home rig", 1_000).unwrap();
        assert_eq!(list_swarms(dir.path()).unwrap().len(), 1);
        forget_swarm(dir.path(), &swarm.swarm_public_key).unwrap();
        assert!(list_swarms(dir.path()).unwrap().is_empty());
        forget_swarm(dir.path(), &swarm.swarm_public_key).unwrap(); // idempotent
    }

    #[test]
    fn an_invalid_swarm_key_cannot_escape_the_directory() {
        let dir = tempfile::tempdir().unwrap();
        // Path-traversal / non-hex keys are rejected before touching the filesystem.
        assert!(read_swarm(dir.path(), "../../etc/passwd").is_err());
        assert!(read_swarm(dir.path(), "not-hex-key").is_err());
        assert!(swarm_file_path(dir.path(), &"a".repeat(64)).is_ok());
    }

    #[test]
    fn preview_helpers_verify_without_persisting() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        let swarm = create_swarm(owner_dir.path(), "Home rig", 1_000).unwrap();
        let req = build_enrollment_request(&member, &swarm.swarm_public_key, "Sam", 2_000).unwrap();
        // Owner previews the request → sees the member fingerprint, nothing persisted.
        let pr = preview_enrollment_request(&req.magnet).unwrap();
        assert_eq!(pr.member_public_key, our_pk(&member));
        let approved =
            approve_member(owner_dir.path(), &swarm.swarm_public_key, &req.magnet, "Sam", HOUR, 3_000).unwrap();
        // Member previews the credential before accepting.
        let pc = preview_credential(&approved.magnet, 3_500).unwrap();
        assert_eq!(pc.swarm_public_key, swarm.swarm_public_key);
    }

    // ── M4-base: the owner-side serve-gate authorizer ──

    /// Owner creates a swarm + approves `member`; returns (owner_dir kept alive by caller, swarm pk,
    /// the signed credential, the member's libp2p peer-id string).
    fn approved_member(
        owner_dir: &Path,
        member: &Identity,
        ttl_secs: u64,
    ) -> (String, MembershipCredential, String) {
        let swarm = create_swarm(owner_dir, "Home rig", 1_000).unwrap();
        let req = build_enrollment_request(member, &swarm.swarm_public_key, "m", 2_000).unwrap();
        let approved =
            approve_member(owner_dir, &swarm.swarm_public_key, &req.magnet, "m", ttl_secs, 3_000).unwrap();
        let member_peer =
            credential_member_peer_id(&approved.credential).unwrap().to_string();
        (swarm.swarm_public_key, approved.credential, member_peer)
    }

    /// Like [`approved_member`] but issues a credential granting exactly `capabilities` (M5).
    fn approved_member_with_caps(
        owner_dir: &Path,
        member: &Identity,
        capabilities: u32,
        ttl_secs: u64,
    ) -> (String, MembershipCredential, String) {
        let swarm = create_swarm(owner_dir, "Home rig", 1_000).unwrap();
        let req = build_enrollment_request(member, &swarm.swarm_public_key, "m", 2_000).unwrap();
        let approved = approve_member_with_caps(
            owner_dir,
            &swarm.swarm_public_key,
            &req.magnet,
            "m",
            ttl_secs,
            capabilities,
            3_000,
        )
        .unwrap();
        let member_peer = credential_member_peer_id(&approved.credential).unwrap().to_string();
        (swarm.swarm_public_key, approved.credential, member_peer)
    }

    #[test]
    fn a_serve_only_credential_cannot_authorize_control() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        let (_swarm, cred, member_peer) = approved_member(owner_dir.path(), &member, 24 * HOUR);
        let auth = SwarmAuthorizer::new(owner_dir.path().to_path_buf());
        // Serve passes...
        assert!(auth.authorize(Some(&cred), &member_peer, 4_000).is_ok());
        // ...but control is refused: the owner never granted CAP_CONTROL.
        assert!(matches!(
            auth.authorize_control(Some(&cred), &member_peer, 4_000).unwrap_err(),
            AuthzError::MissingCapability { .. },
        ));
    }

    #[test]
    fn a_control_credential_authorizes_control_and_serve_when_granted_both() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        let (_swarm, cred, member_peer) =
            approved_member_with_caps(owner_dir.path(), &member, CAP_SERVE | CAP_CONTROL, 24 * HOUR);
        let auth = SwarmAuthorizer::new(owner_dir.path().to_path_buf());
        let ctl = auth.authorize_control(Some(&cred), &member_peer, 4_000).unwrap();
        assert_eq!(ctl.member_public_key, our_pk(&member));
        // Granted both, so serve still works too.
        assert!(auth.authorize(Some(&cred), &member_peer, 4_000).is_ok());
    }

    #[test]
    fn a_control_only_credential_cannot_serve() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        // CAP_CONTROL without CAP_SERVE — a pure remote (can command, can't consume).
        let (_swarm, cred, member_peer) =
            approved_member_with_caps(owner_dir.path(), &member, CAP_CONTROL, 24 * HOUR);
        let auth = SwarmAuthorizer::new(owner_dir.path().to_path_buf());
        assert!(auth.authorize_control(Some(&cred), &member_peer, 4_000).is_ok());
        assert!(matches!(
            auth.authorize(Some(&cred), &member_peer, 4_000).unwrap_err(),
            AuthzError::MissingCapability { .. },
        ));
    }

    #[test]
    fn control_authz_still_binds_to_the_connecting_peer() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        let (_swarm, cred, _member_peer) =
            approved_member_with_caps(owner_dir.path(), &member, CAP_SERVE | CAP_CONTROL, 24 * HOUR);
        let auth = SwarmAuthorizer::new(owner_dir.path().to_path_buf());
        // A stolen control credential presented from a different peer id is refused.
        assert!(matches!(
            auth.authorize_control(Some(&cred), "12D3KooWimposter", 4_000).unwrap_err(),
            AuthzError::WrongPeer { .. },
        ));
    }

    #[test]
    fn authorizer_admits_a_valid_credential_bound_to_the_connecting_peer() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        let (_swarm, cred, member_peer) = approved_member(owner_dir.path(), &member, 24 * HOUR);
        let auth = SwarmAuthorizer::new(owner_dir.path().to_path_buf());
        let ok = auth.authorize(Some(&cred), &member_peer, 4_000).unwrap();
        assert_eq!(ok.member_public_key, our_pk(&member));
    }

    #[test]
    fn authorizer_refuses_a_private_serve_with_no_credential() {
        let owner_dir = tempfile::tempdir().unwrap();
        let auth = SwarmAuthorizer::new(owner_dir.path().to_path_buf());
        assert_eq!(auth.authorize(None, "12D3KooWanyone", 4_000).unwrap_err(), AuthzError::NoCredential);
    }

    #[test]
    fn authorizer_refuses_a_credential_for_a_swarm_we_do_not_own() {
        // A credential issued by a DIFFERENT owner (a swarm this provider doesn't own) is refused —
        // the provider can't vouch for or revoke a group whose key it doesn't hold (guardrail #3).
        let other_owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        let (_swarm, cred, member_peer) = approved_member(other_owner_dir.path(), &member, 24 * HOUR);
        // A provider with an EMPTY swarms dir (owns nothing).
        let our_dir = tempfile::tempdir().unwrap();
        let auth = SwarmAuthorizer::new(our_dir.path().to_path_buf());
        assert!(matches!(
            auth.authorize(Some(&cred), &member_peer, 4_000).unwrap_err(),
            AuthzError::UnknownSwarm(_)
        ));
    }

    #[test]
    fn authorizer_refuses_a_credential_bound_to_a_different_peer() {
        // A valid credential presented over a connection from a DIFFERENT peer id than it authorises
        // (a stolen/replayed credential) is refused — trust binds to member_public_key -> peer id.
        let owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        let (_swarm, cred, _member_peer) = approved_member(owner_dir.path(), &member, 24 * HOUR);
        let auth = SwarmAuthorizer::new(owner_dir.path().to_path_buf());
        let err = auth.authorize(Some(&cred), "12D3KooWimposter", 4_000).unwrap_err();
        assert!(matches!(err, AuthzError::WrongPeer { .. }));
    }

    #[test]
    fn authorizer_refuses_an_expired_credential() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        // TTL 1s → issued at 3_000, expires at 4_000.
        let (_swarm, cred, member_peer) = approved_member(owner_dir.path(), &member, 1);
        let auth = SwarmAuthorizer::new(owner_dir.path().to_path_buf());
        assert!(auth.authorize(Some(&cred), &member_peer, 3_999).is_ok(), "still valid before expiry");
        let err = auth.authorize(Some(&cred), &member_peer, 4_000).unwrap_err();
        assert!(matches!(err, AuthzError::NotAuthorized(_)));
    }

    #[test]
    fn authorizer_hot_reloads_a_revocation() {
        // A member admitted now must be refused after the owner revokes them — the authorizer picks
        // up the rewritten swarm file (dir mtime changes on the temp+rename).
        let owner_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        let (swarm, cred, member_peer) = approved_member(owner_dir.path(), &member, 24 * HOUR);
        let auth = SwarmAuthorizer::new(owner_dir.path().to_path_buf());
        assert!(auth.authorize(Some(&cred), &member_peer, 4_000).is_ok(), "admitted before revoke");
        revoke_member(owner_dir.path(), &swarm, &our_pk(&member)).unwrap();
        let err = auth.authorize(Some(&cred), &member_peer, 4_000).unwrap_err();
        assert!(
            matches!(err, AuthzError::NotAuthorized(MembershipError::Revoked(_))),
            "revoked member must be refused after hot-reload, got: {err:?}"
        );
    }

    #[test]
    fn credential_store_returns_a_held_unexpired_credential() {
        // A member node's CredentialStore surfaces the credential it holds (from its member record),
        // and stops offering it once expired.
        let owner_dir = tempfile::tempdir().unwrap();
        let member_dir = tempfile::tempdir().unwrap();
        let member = an_identity();
        // TTL 1s → issued 3_000, expires 4_000.
        let (swarm, cred, _peer) = approved_member(owner_dir.path(), &member, 1);
        let mut member_record = SwarmRecord::new(swarm, "Home rig".into(), SwarmRole::Member, 4_000);
        member_record.credential = Some(cred);
        write_swarm(member_dir.path(), &member_record).unwrap();
        let store = CredentialStore::new(member_dir.path().to_path_buf());
        assert!(store.credential_for(3_500).is_some(), "held credential offered before expiry");
        assert!(store.credential_for(4_000).is_none(), "expired credential not offered");
        // An empty dir yields nothing.
        let empty = tempfile::tempdir().unwrap();
        assert!(CredentialStore::new(empty.path().to_path_buf()).credential_for(3_500).is_none());
    }

    #[test]
    fn a_members_provider_authorizes_only_with_provide_and_applies_the_signed_list() {
        let t = now_unix_ms();
        // Private swarms v2 (decision D1): a member's provider verifies other members itself, but only
        // for a swarm it holds a Provide credential for, and against the newest signed revocation list
        // (the owner's own set never reaches it). A consume-only member's node authorizes nobody.
        let owner_dir = tempfile::tempdir().unwrap();
        let consumer_dir = tempfile::tempdir().unwrap();
        let provider_dir = tempfile::tempdir().unwrap();
        let (provider, other) = (an_identity(), an_identity());
        let swarm = create_swarm(owner_dir.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let approve = |who: &Identity, caps: u32| {
            let req = build_enrollment_request(who, &swarm, "m", 2_000).unwrap();
            approve_member_with_caps(owner_dir.path(), &swarm, &req.magnet, "m", 24 * HOUR, caps, t).unwrap()
        };
        // A consume-only member's node: not trusted to judge anyone.
        let consume_only = approve(&provider, CAP_SERVE);
        accept_credential(consumer_dir.path(), &provider, &consume_only.magnet, "", t + 500).unwrap();
        let other_cred = approve(&other, CAP_SERVE).credential;
        let other_peer = other.libp2p_peer_id.to_string();
        assert!(matches!(
            SwarmAuthorizer::new(consumer_dir.path().to_path_buf()).authorize(Some(&other_cred), &other_peer, t + 1_000),
            Err(AuthzError::UnknownSwarm(_))
        ));
        // With Provide (the default grant): it authorizes the other member.
        let with_provide = approve(&provider, DEFAULT_MEMBER_CAPS);
        let view = accept_credential(provider_dir.path(), &provider, &with_provide.magnet, "", t + 500).unwrap();
        assert_eq!(view.role, SwarmRole::Member);
        let rec = read_swarm(provider_dir.path(), &swarm).unwrap().unwrap();
        assert!(rec.provide_capable_credential().is_some());
        assert!(rec.swarm_keys().is_some(), "the swarm secret opened with the member's key");
        assert_eq!(
            rec.swarm_keys().unwrap().tag,
            read_swarm(owner_dir.path(), &swarm).unwrap().unwrap().swarm_keys().unwrap().tag,
            "the member's secret is the owner's"
        );
        let auth = SwarmAuthorizer::new(provider_dir.path().to_path_buf());
        auth.authorize(Some(&other_cred), &other_peer, t + 1_000).unwrap();
        // The owner revokes the other member; once the signed list reaches the member's provider, it
        // refuses too.
        revoke_member(owner_dir.path(), &swarm, &our_pk(&other)).unwrap();
        let list = read_swarm(owner_dir.path(), &swarm).unwrap().unwrap().revocations.parts[0].clone();
        assert_eq!(list.version, 1);
        let mut rec = read_swarm(provider_dir.path(), &swarm).unwrap().unwrap();
        assert!(rec.revocations.accept(&list, &swarm, None).unwrap());
        write_swarm(provider_dir.path(), &rec).unwrap();
        assert!(matches!(
            auth.authorize(Some(&other_cred), &other_peer, t + 1_000),
            Err(AuthzError::NotAuthorized(MembershipError::Revoked(_)))
        ));
    }

    /// The join a member's process sends: its saved requests and statement, with a proof for the
    /// owner node `me` made by `sender` at `at`.
    fn join_wire(join: &PendingJoin, me: &str, sender: &Identity, at: u64) -> openhydra_network::swarm_enroll::EnrollWire {
        let st = join.statement.clone().unwrap();
        let proof = openhydra_network::swarm_enroll::DialProof::sign(me, Some(&st), at, &sender.keypair).unwrap();
        openhydra_network::swarm_enroll::EnrollWire::Join { requests: join.requests.clone(), roles: join.roles.clone(), statement: Some(st), proof: Some(proof) }
    }

    /// A one-key device's join with `code` (signed at `at`), sent to `me`.
    fn one_key_join(swarm: &str, who: &Identity, code: &str, me: &str, at: u64) -> openhydra_network::swarm_enroll::EnrollWire {
        use openhydra_network::swarm_enroll::{code_hash, DeviceStatement, DialProof, EnrollWire};
        let st = DeviceStatement::sign(swarm, &code_hash(swarm, code), at, &[&who.keypair]).unwrap();
        let proof = DialProof::sign(me, Some(&st), at, &who.keypair).unwrap();
        EnrollWire::Join { requests: vec![build_enrollment_request(who, swarm, "o", at).unwrap().request], roles: vec!["both".into()], statement: Some(st), proof: Some(proof) }
    }

    /// Fix plan G (D6, Sam 2 Dec 2026), owner side: a statement no older than its invite (less 5
    /// minutes) and no more than 5 minutes ahead; an old invite record (no time) reads; a device can't
    /// bundle a key it doesn't hold; a statement replayed to another owner node, or re-wrapped by a
    /// stranger, is refused; failing over to another owner node with a fresh proof works; a
    /// single-use invite counts devices; per-key results ("approved to use, not to serve"); the
    /// control key belongs to the device and goes with it on revoke.
    #[test]
    fn device_joins_are_bound_fresh_and_counted_by_device() {
        use openhydra_network::swarm_enroll::{code_hash, DeviceStatement, DialProof, EnrollStatus, EnrollWire, Invite, STATEMENT_SKEW_MS};
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let (n1, n2) = (an_identity().libp2p_peer_id.to_string(), an_identity().libp2p_peer_id.to_string());
        let (node1, node2) = (n1.as_str(), n2.as_str());
        let t = now_unix_ms();
        let make = |auto: bool, caps: u32, uses: u32, at: u64| {
            let m = create_invite(owner.path(), &swarm, node1, &[], HOUR * 1000, auto, caps, 0, uses, at).unwrap();
            Invite::from_magnet(&m).unwrap().code
        };
        let join = |who: &[&Identity], roles: &[&str], code: &str, st_at: u64, me: &str, sender: &Identity, at: u64| {
            let kps: Vec<_> = who.iter().map(|i| &i.keypair).collect();
            let st = DeviceStatement::sign(&swarm, &code_hash(&swarm, code), st_at, &kps).unwrap();
            let proof = DialProof::sign(me, Some(&st), at, &sender.keypair).unwrap();
            let requests = who.iter().take(roles.len()).map(|i| build_enrollment_request(i, &swarm, "dev", at).unwrap().request).collect();
            EnrollWire::Join { requests, roles: roles.iter().map(|r| r.to_string()).collect(), statement: Some(st), proof: Some(proof) }
        };
        let peer = |i: &Identity| i.libp2p_peer_id.to_string();

        // Freshness against the invite's time (owner's clock): 4 minutes before it accepted, 6 refused;
        // more than 5 minutes ahead of now refused.
        let made = t + 10 * 60_000;
        let code = make(false, DEFAULT_MEMBER_CAPS, 0, made);
        let now = made + 60_000;
        for (st_at, ok) in [(made - 4 * 60_000, true), (made - 6 * 60_000, false), (now + STATEMENT_SKEW_MS + 60_000, false), (now + 4 * 60_000, true)] {
            let d = an_identity();
            let r = handle_enroll(owner.path(), join(&[&d], &["both"], &code, st_at, node1, &d, now), node1, &peer(&d), now);
            assert_eq!(r.status == EnrollStatus::Pending, ok, "statement at {st_at} (invite {made}, now {now}): {}", r.message);
        }
        // An invite record from before its time was kept reads, with that check skipped.
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        let mut old = serde_json::to_value(&rec.invites[0]).unwrap();
        old.as_object_mut().unwrap().remove("created_at");
        rec.invites[0] = serde_json::from_value(old).unwrap();
        assert_eq!(rec.invites[0].created_at, 0);
        write_swarm(owner.path(), &rec).unwrap();
        let d = an_identity();
        let r = handle_enroll(owner.path(), join(&[&d], &["both"], &code, made - 60 * 60_000, node1, &d, now), node1, &peer(&d), now);
        assert_eq!(r.status, EnrollStatus::Pending, "{}", r.message);

        // A device can't bundle a victim's key: a request for a key the statement doesn't bind, or a
        // statement naming a key that didn't sign it.
        let (dev, victim) = (an_identity(), an_identity());
        let EnrollWire::Join { statement, proof, .. } = join(&[&dev], &["both"], &code, now, node1, &dev, now) else { panic!() };
        let smuggled = EnrollWire::Join {
            requests: vec![build_enrollment_request(&dev, &swarm, "x", now).unwrap().request, build_enrollment_request(&victim, &swarm, "x", now).unwrap().request],
            roles: vec!["consume".into(), "provide".into()],
            statement: statement.clone(),
            proof: proof.clone(),
        };
        assert_eq!(handle_enroll(owner.path(), smuggled, node1, &peer(&dev), now).status, EnrollStatus::Refused);
        let mut st = statement.clone().unwrap();
        st.keys.push(our_pk(&victim));
        st.keys.sort();
        st.signatures.push(st.signatures[0].clone());
        let proof2 = DialProof::sign(node1, Some(&st), now, &dev.keypair).unwrap();
        let forged = EnrollWire::Join { requests: vec![build_enrollment_request(&dev, &swarm, "x", now).unwrap().request], roles: vec!["both".into()], statement: Some(st), proof: Some(proof2) };
        assert_eq!(handle_enroll(owner.path(), forged, node1, &peer(&dev), now).status, EnrollStatus::Refused);
        // Replayed to the other owner node, or by a stranger's connection: refused. Failing over to
        // node 2 with a fresh proof for it: taken.
        let wire = EnrollWire::Join { requests: vec![build_enrollment_request(&dev, &swarm, "x", now).unwrap().request], roles: vec!["both".into()], statement: statement.clone(), proof };
        assert_eq!(handle_enroll(owner.path(), wire.clone(), node2, &peer(&dev), now).status, EnrollStatus::Refused, "a proof for node 1 at node 2");
        assert_eq!(handle_enroll(owner.path(), wire, node1, &peer(&an_identity()), now).status, EnrollStatus::Refused, "over a stranger's connection");
        let fresh = DialProof::sign(node2, statement.as_ref(), now + 1, &dev.keypair).unwrap();
        let failover = EnrollWire::Join { requests: vec![build_enrollment_request(&dev, &swarm, "x", now).unwrap().request], roles: vec!["both".into()], statement, proof: Some(fresh) };
        assert_eq!(handle_enroll(owner.path(), failover, node2, &peer(&dev), now + 1).status, EnrollStatus::Pending);

        // An invite that approves one device on its own and lets it use, not serve: a three-key device
        // (consumer, provider, control) is let in once, its consumer granted, its provider declined.
        let member_dir = tempfile::tempdir().unwrap();
        let auto = create_invite(owner.path(), &swarm, node1, &[], HOUR * 1000, true, CAP_SERVE, 0, 1, now).unwrap();
        let (c, p, k) = (an_identity(), an_identity(), an_identity());
        request_join(member_dir.path(), &auto, &c, Some(&p), Some(&k), "laptop", now).unwrap();
        let mrec = read_swarm(member_dir.path(), &swarm).unwrap().unwrap();
        let mjoin = mrec.join.clone().unwrap();
        assert_eq!(mjoin.statement.as_ref().unwrap().keys.len(), 3, "the control key is bound too");
        assert_eq!(mjoin.requests.len(), 2, "but not asked for online");
        let r = handle_enroll(owner.path(), join_wire(&mjoin, node1, &c, now), node1, &peer(&c), now);
        assert_eq!(r.status, EnrollStatus::Approved, "{}", r.message);
        assert_eq!(r.credentials.len(), 1);
        let by_key = |pk: &str| r.results.iter().find(|x| x.member_public_key == pk).unwrap();
        assert!(by_key(&our_pk(&c)).granted);
        assert!(!by_key(&our_pk(&p)).granted && by_key(&our_pk(&p)).message.contains("serve"));
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().invites.last().unwrap().uses, 1, "one device, one use");
        // The member stops asking: its join is done, and it says what it got.
        note_declined(member_dir.path(), &swarm, &r.results);
        store_online_credentials(member_dir.path(), &swarm, &r.credentials, r.keychain.as_ref(), &[&c, &p], "", now).unwrap();
        let mrec = read_swarm(member_dir.path(), &swarm).unwrap().unwrap();
        assert!(mrec.join.is_none(), "every key held or declined");
        assert_eq!(mrec.to_view().grant_note.as_deref(), Some("approved to use, not to serve"));
        // Another device on the used-up invite waits for the owner.
        let e = an_identity();
        let ecode = Invite::from_magnet(&auto).unwrap().code;
        assert_eq!(handle_enroll(owner.path(), join(&[&e], &["both"], &ecode, now, node1, &e, now), node1, &peer(&e), now).status, EnrollStatus::Pending);
        // The control key, granted by hand later, belongs to the device; revoking the consumer key
        // revokes all three.
        approve_member_with_caps(owner.path(), &swarm, &build_enrollment_request(&k, &swarm, "laptop", now).unwrap().magnet, "laptop", 3600, CAP_CONTROL, now).unwrap();
        let o = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        let device = o.members.iter().find(|m| m.member_public_key == our_pk(&c)).unwrap().device.clone();
        assert!(!device.is_empty());
        assert_eq!(o.members.iter().find(|m| m.member_public_key == our_pk(&k)).unwrap().device, device);
        revoke_member(owner.path(), &swarm, &our_pk(&c)).unwrap();
        let o = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        for key in [&c, &p, &k] {
            assert!(o.revoked.contains(&our_pk(key)), "every key of the device");
        }
    }

    /// Fix plan A: `--allow-swarm-peers` lets in, on the owner, its members and the nodes whose join
    /// waits while an invite is open (not once every invite has expired); on a member, the owner's
    /// nodes.
    #[test]
    fn the_allowlist_takes_joiners_members_and_owner_nodes() {
        use openhydra_network::swarm_enroll::{EnrollStatus, Invite};
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let node = an_identity().libp2p_peer_id.to_string();
        let t = now_unix_ms();
        let inv = create_invite(owner.path(), &swarm, &node, &[], 60_000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap();
        let code = Invite::from_magnet(&inv).unwrap().code;
        let joiner = an_identity();
        let jp = joiner.libp2p_peer_id.to_string();
        assert_eq!(handle_enroll(owner.path(), one_key_join(&swarm, &joiner, &code, &node, t), &node, &jp, t).status, EnrollStatus::Pending);
        assert!(swarm_peer_ids(owner.path(), t).contains(&jp), "a joiner waiting, the invite open");
        assert!(!swarm_peer_ids(owner.path(), t + 61_000).contains(&jp), "the invite expired");
        let m = an_identity();
        approve_member(owner.path(), &swarm, &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap();
        assert!(swarm_peer_ids(owner.path(), t + 61_000).contains(&m.libp2p_peer_id.to_string()), "a member");
        // The member's side: the owner's node from its invite.
        let member = tempfile::tempdir().unwrap();
        request_join(member.path(), &inv, &an_identity(), None, None, "x", t).unwrap();
        assert!(swarm_peer_ids(member.path(), t).contains(&node));
    }

    /// Fix plan A (Sam, 2 Dec 2026): an owner with members, an open invite or a request waiting is
    /// kept reachable; once nothing is active (invite expired, members revoked or long expired), it
    /// isn't, and may idle.
    #[test]
    fn an_active_swarm_keeps_its_owner_reachable() {
        let owner = tempfile::tempdir().unwrap();
        let t = now_unix_ms();
        assert!(!owns_active_swarm(owner.path(), t), "no swarm");
        let swarm = create_swarm(owner.path(), "Acme", t).unwrap().swarm_public_key;
        assert!(!owns_active_swarm(owner.path(), t), "a swarm with nobody in it");
        // The app is about to invite: reachable for a while, so the invite can name a relay circuit.
        want_reach(owner.path(), &swarm, t).unwrap();
        assert!(owns_active_swarm(owner.path(), t + REACH_WANTED_MS - 1));
        assert!(!owns_active_swarm(owner.path(), t + REACH_WANTED_MS));
        let st = serde_json::json!({"relay_reservations": [], "external_addrs": [], "listen_addrs": ["/ip4/192.168.1.2/tcp/1"]});
        assert!(!holds_relay_circuit(&st) && invite_addrs(&st, false).is_empty() && invite_addrs(&st, true).len() == 1);
        // No relay: refused, unless LAN addresses are asked for and there are some (Sam, 2 Dec 2026).
        assert!(invite_addrs_checked(&st, false).unwrap_err().contains("not reachable from outside yet"));
        assert_eq!(invite_addrs_checked(&st, true).unwrap(), vec!["/ip4/192.168.1.2/tcp/1".to_string()]);
        let nothing = serde_json::json!({"relay_reservations": [], "external_addrs": [], "listen_addrs": ["/ip4/127.0.0.1/tcp/1"]});
        assert!(invite_addrs_checked(&nothing, true).is_err(), "no local address either");
        let relayed = serde_json::json!({"relay_reservations": ["/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wQfB4e4Yy3XhQb1fJ1v8RKzMZ6pNnA7c6GmvAEqMq"], "external_addrs": [], "listen_addrs": ["/ip4/192.168.1.2/tcp/1"]});
        assert_eq!(invite_addrs_checked(&relayed, false).unwrap().len(), 1, "the circuit only");
        assert_eq!(invite_addrs_checked(&relayed, true).unwrap().len(), 2, "the circuit and the LAN address");
        // A public address AutoNAT confirmed (a VPS, a forwarded port): reachable without a relay.
        let vps = serde_json::json!({"relay_reservations": [], "external_addrs": ["/ip4/203.0.113.9/tcp/4001"], "listen_addrs": [], "kad_server_mode": true, "autonat_private": false});
        assert_eq!(invite_addrs_checked(&vps, false).unwrap(), vec!["/ip4/203.0.113.9/tcp/4001".to_string()]);
        // Not confirmed (a UPnP candidate, or a Private verdict), or only a private address: refused.
        for not in [
            serde_json::json!({"relay_reservations": [], "external_addrs": ["/ip4/203.0.113.9/tcp/4001"], "listen_addrs": [], "kad_server_mode": false}),
            serde_json::json!({"relay_reservations": [], "external_addrs": ["/ip4/203.0.113.9/tcp/4001"], "listen_addrs": [], "kad_server_mode": true, "autonat_private": true}),
            serde_json::json!({"relay_reservations": [], "external_addrs": ["/ip4/10.1.2.3/tcp/4001"], "listen_addrs": [], "kad_server_mode": true}),
        ] {
            assert!(invite_addrs_checked(&not, false).is_err(), "{not}");
        }
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        rec.reach_wanted_at = 0;
        write_swarm(owner.path(), &rec).unwrap();
        let node = an_identity().libp2p_peer_id.to_string();
        create_invite(owner.path(), &swarm, &node, &[], 60_000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap();
        assert!(owns_active_swarm(owner.path(), t), "an open invite");
        assert!(!owns_active_swarm(owner.path(), t + 61_000), "the invite expired");
        let m = an_identity();
        approve_member(owner.path(), &swarm, &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap();
        assert!(owns_active_swarm(owner.path(), t + 61_000), "a member");
        assert!(!owns_active_swarm(owner.path(), t + 3_600_000 + RENEW_GRACE_MS + 1), "its credential long expired");
        revoke_member(owner.path(), &swarm, &our_pk(&m)).unwrap();
        assert!(!owns_active_swarm(owner.path(), t + 61_000), "revoked");
        // A member's record never counts.
        let member_dir = tempfile::tempdir().unwrap();
        accept_credential(member_dir.path(), &m, &approve_member(owner.path(), &create_swarm(owner.path(), "B", t).unwrap().swarm_public_key, &build_enrollment_request(&m, "", "m", t).unwrap().magnet, "m", 3600, t).unwrap().magnet, "", t).unwrap();
        assert!(!owns_active_swarm(member_dir.path(), t));
    }

    /// Fix plan J (F45): requests expire when read (by age, or with their invite), a few devices wait
    /// on one invite at most, and an invite approved by hand lets in only so many devices.
    #[test]
    fn pending_requests_go_with_their_invite_and_invites_have_limits() {
        use openhydra_network::swarm_enroll::{EnrollStatus, Invite};
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let node = an_identity().libp2p_peer_id.to_string();
        let t = now_unix_ms();
        let join = |code: &str, who: &Identity, at: u64| handle_enroll(owner.path(), one_key_join(&swarm, who, code, &node, at), &node, &who.libp2p_peer_id.to_string(), at).status;
        // A short invite, by hand: its waiting request goes when it expires (on read, and for approval).
        let short = Invite::from_magnet(&create_invite(owner.path(), &swarm, &node, &[], 60_000, false, DEFAULT_MEMBER_CAPS, 0, 2, t).unwrap()).unwrap().code;
        let a = an_identity();
        assert_eq!(join(&short, &a, t), EnrollStatus::Pending);
        let view = |_: bool| read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view().pending.len();
        assert_eq!(view(true), 1);
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        rec.invites[0].expires_at = t - 1; // as if its time had passed
        write_swarm(owner.path(), &rec).unwrap();
        assert_eq!(view(true), 0, "gone with its invite, on read");
        assert!(approve_pending(owner.path(), &swarm, &our_pk(&a), None, 3600, t).is_err(), "and can't be approved");
        // A request from before invites were kept: by age alone.
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        let old = an_identity();
        rec.pending.push(PendingRequest { request: build_enrollment_request(&old, &swarm, "old", t).unwrap().request, role: "both".into(), received_at: t, code: String::new(), from_peer: old.libp2p_peer_id.to_string(), device: String::new(), invite: String::new(), invite_caps: None });
        write_swarm(owner.path(), &rec).unwrap();
        assert_eq!(view(true), 1);
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        rec.pending.iter_mut().find(|p| p.request.member_public_key == our_pk(&old)).unwrap().received_at = t - PENDING_KEEP_MS;
        write_swarm(owner.path(), &rec).unwrap();
        assert_eq!(view(true), 0, "a week old");

        // By hand, two uses: two devices approved, the third refused.
        let two = Invite::from_magnet(&create_invite(owner.path(), &swarm, &node, &[], HOUR * 1000, false, DEFAULT_MEMBER_CAPS, 0, 2, t).unwrap()).unwrap().code;
        for _ in 0..2 {
            let d = an_identity();
            assert_eq!(join(&two, &d, t), EnrollStatus::Pending);
            approve_pending(owner.path(), &swarm, &our_pk(&d), None, 3600, t).unwrap();
        }
        assert_eq!(join(&two, &an_identity(), t), EnrollStatus::Refused, "used up");
        // At most 8 devices wait on one invite.
        let many = Invite::from_magnet(&create_invite(owner.path(), &swarm, &node, &[], HOUR * 1000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap()).unwrap().code;
        for _ in 0..MAX_PENDING_PER_INVITE {
            assert_eq!(join(&many, &an_identity(), t), EnrollStatus::Pending);
        }
        let ninth = an_identity();
        assert_eq!(join(&many, &ninth, t), EnrollStatus::Refused);
        // A device already waiting asking again isn't a new one.
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        let first = rec.pending.iter().find(|p| p.invite == openhydra_network::swarm_enroll::code_hash(&swarm, &many)).unwrap().clone();
        rec.pending.retain(|p| p.request.member_public_key != first.request.member_public_key);
        write_swarm(owner.path(), &rec).unwrap();
        assert_eq!(join(&many, &ninth, t), EnrollStatus::Pending, "room again");
    }

    /// Fix plan J (F44): a renewal issues the claims the owner's record holds, not the presented
    /// credential's; a record from before (no capabilities kept) takes its grant and claims from its
    /// first renewal, and keeps them from then on.
    #[test]
    fn a_renewal_issues_the_records_claims() {
        use openhydra_network::swarm_enroll::{sign_renew, EnrollStatus};
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let me = "owner-node";
        let t = now_unix_ms();
        let m = an_identity();
        let cred = approve_member(owner.path(), &swarm, &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap().credential;
        assert!(cred.teams.is_empty());
        let claims = MemberClaims { teams: vec!["research".into()], quota_class: "gold".into(), ..Default::default() };
        set_member_claims(owner.path(), &swarm, &our_pk(&m), claims.clone()).unwrap();
        let renew = |c: MembershipCredential, at: u64| handle_enroll(owner.path(), sign_renew(c, me, at, &m.keypair).unwrap(), me, &m.libp2p_peer_id.to_string(), at);
        let r = renew(cred.clone(), t + 1);
        assert_eq!(r.status, EnrollStatus::Approved, "{}", r.message);
        assert_eq!(MemberClaims::of(&r.credentials[0]), claims, "the record's claims");
        // The owner narrows them: the next renewal of the older, wider credential gets the new ones.
        set_member_claims(owner.path(), &swarm, &our_pk(&m), MemberClaims::default()).unwrap();
        let r = renew(r.credentials[0].clone(), t + 2);
        assert!(MemberClaims::of(&r.credentials[0]).is_empty(), "not what the presented credential carried");

        // A legacy record (no capabilities, no claims kept): its first renewal sets them from the
        // credential the owner issued, and they stay.
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        let mm = rec.members.iter_mut().find(|x| x.member_public_key == our_pk(&m)).unwrap();
        mm.caps = 0;
        mm.claims = MemberClaims::default();
        write_swarm(owner.path(), &rec).unwrap();
        let mut legacy = r.credentials[0].clone();
        legacy.teams = vec!["old".into()];
        legacy.signature.clear();
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        let legacy = sign_as_owner(&rec, legacy, t + 3).unwrap();
        let r = renew(legacy.clone(), t + 4);
        assert_eq!(r.status, EnrollStatus::Approved, "{}", r.message);
        assert_eq!(r.credentials[0].teams, vec!["old".to_string()]);
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        let mm = rec.members.iter().find(|x| x.member_public_key == our_pk(&m)).unwrap();
        assert_eq!(mm.caps, legacy.effective_capabilities(), "its grant, kept");
        assert_eq!(mm.claims.teams, vec!["old".to_string()]);
    }

    /// The fields a 0.3.25 build knows of a swarm record; it drops the rest when it rewrites a file.
    const FIELDS_0325: [&str; 10] = ["schema_version", "swarm_public_key", "label", "role", "group_secret_key", "members", "revoked", "credential", "control_credential", "created_at"];

    /// Rewrite a swarm file as a 0.3.25 build would (keeping only what it knows), after `change`.
    fn rewrite_as_0325(dir: &Path, swarm: &str, change: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>)) {
        let path = swarm_file_path(dir, swarm).unwrap();
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let mut old: serde_json::Map<String, serde_json::Value> = v.as_object().unwrap().iter().filter(|(k, _)| FIELDS_0325.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
        change(&mut old);
        std::fs::write(&path, serde_json::to_string_pretty(&serde_json::Value::Object(old)).unwrap()).unwrap();
    }

    /// Fix plan F (O6): a record an older build rewrote keeps what that build doesn't know (from the
    /// sibling file) and what it changed (its own fields, here a revocation), which then enters the
    /// log; a record this build wrote is read as written.
    #[test]
    fn a_record_survives_a_rewrite_by_an_older_build() {
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let t = now_unix_ms();
        catalogue_change(owner.path(), &swarm, vec![parse_catalogue_entry("m=fam/8b@sha256:aa").unwrap()], &[], t).unwrap();
        let (x, y) = (an_identity(), an_identity());
        for who in [&x, &y] {
            approve_member(owner.path(), &swarm, &build_enrollment_request(who, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap();
        }
        revoke_member(owner.path(), &swarm, &our_pk(&x)).unwrap();
        let before = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert!(swarm_file_path(owner.path(), &swarm).unwrap().with_extension("swarm2").exists(), "the sibling");
        // An older build revokes Y its own way, and rewrites the file.
        let ypk = our_pk(&y);
        rewrite_as_0325(owner.path(), &swarm, |o| {
            o["revoked"].as_array_mut().unwrap().push(ypk.clone().into());
            o["members"].as_array_mut().unwrap().retain(|m| m["member_public_key"] != ypk.as_str());
        });
        let after = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert_eq!(after.catalogue, before.catalogue, "the catalogue, from the sibling");
        assert_eq!(after.keychain, before.keychain);
        assert_eq!(after.swarm_secret, before.swarm_secret);
        assert!(after.revoked_log.contains_key(&our_pk(&x)), "the log, from the sibling");
        assert!(after.revoked.contains(&ypk), "the older build's revocation kept");
        assert!(!after.members.iter().any(|m| m.member_public_key == ypk));
        // The next pass brings Y into the log and the signed list.
        assert_eq!(ensure_own_credentials(owner.path(), None, None, t + 1), 1);
        let up = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert!(up.revoked_log.contains_key(&ypk));
        assert!(up.revocations.revoked().contains(&ypk), "in the published list");
        assert_eq!(ensure_own_credentials(owner.path(), None, None, t + 2), 0, "once");
        // Written by this build: no overlay (the file says so).
        let text = std::fs::read_to_string(swarm_file_path(owner.path(), &swarm).unwrap()).unwrap();
        assert!(text.contains("\"format\": 2"));
        // Forgetting the swarm takes the sibling too.
        forget_swarm(owner.path(), &swarm).unwrap();
        assert!(!swarm_file_path(owner.path(), &swarm).unwrap().with_extension("swarm2").exists());
    }

    /// Fix plan F (D3, O2): an owner record from 0.3.25 (no sibling) upgrades in place, its earlier
    /// revocations entering the log and the list; members from then show as needing an update; and
    /// a 0.3.25 credential is refused with "needs update", whatever the swarm's key set says.
    #[test]
    fn a_0325_swarm_upgrades_in_place_and_its_old_credentials_need_an_update() {
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let t = now_unix_ms();
        let (old_member, gone) = (an_identity(), an_identity());
        approve_member(owner.path(), &swarm, &build_enrollment_request(&old_member, &swarm, "laptop", t).unwrap().magnet, "laptop", 3600, t).unwrap();
        // As 0.3.25 left it: its fields only, a member with no grant kept, a revoked key, no sibling.
        let (old_pk, gone_pk) = (our_pk(&old_member), our_pk(&gone));
        rewrite_as_0325(owner.path(), &swarm, |o| {
            o["revoked"] = serde_json::json!([gone_pk.clone()]);
            for m in o["members"].as_array_mut().unwrap() {
                m.as_object_mut().unwrap().retain(|k, _| ["member_public_key", "member_openhydra_peer_id", "label", "issued_at", "expires_at"].contains(&k.as_str()));
            }
        });
        let _ = std::fs::remove_file(swarm_file_path(owner.path(), &swarm).unwrap().with_extension("swarm2"));
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert!(rec.revoked_log.is_empty() && rec.swarm_secret.is_none());
        assert_eq!(rec.to_view().needs_update.len(), 1, "a member from before v2");
        assert_eq!(rec.to_view().needs_update[0].member_public_key, old_pk);
        // The next pass upgrades it.
        ensure_own_credentials(owner.path(), None, None, t + 1);
        let up = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert!(up.swarm_secret.is_some(), "a swarm secret");
        assert!(up.revoked_log.contains_key(&gone_pk) && up.revocations.revoked().contains(&gone_pk), "its earlier revocation in the log and the list");
        assert_eq!(up.revoked_log[&gone_pk].max_expiry, 0, "unknown: kept for good");
        // A 0.3.25 credential (schema 1) is refused by the owner's provider, saying what to do.
        let cred0325 = sign_as_owner(&up, MembershipCredential::new_unsigned(old_pk.clone(), "", "Acme", t, t + 3_600_000), t).unwrap();
        assert!(cred0325.schema_version < openhydra_network::membership::CRED_SCHEMA_CLAIMS);
        let auth = SwarmAuthorizer::new(owner.path().to_path_buf());
        let peer = openhydra_network::membership::peer_id_of_public_key_hex(&old_pk).unwrap().to_string();
        let err = auth.authorize(Some(&cred0325), &peer, t + 2).unwrap_err();
        assert!(err.to_string().contains("needs update"), "{err}");
        // A current one is let in.
        let cur = approve_member(owner.path(), &swarm, &build_enrollment_request(&an_identity(), &swarm, "new", t).unwrap().magnet, "new", 3600, t).unwrap().credential;
        assert!(cur.schema_version >= openhydra_network::membership::CRED_SCHEMA_CLAIMS);
    }

    /// Fix plan I (D9): the swarms lock is the OS's: a second holder waits until the first lets go;
    /// the lock file stays; and many writers under it lose no update.
    #[test]
    fn the_swarms_lock_is_exclusive_and_loses_no_update() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().to_path_buf();
        let first = SwarmsLock::acquire(&dir).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let dir2 = dir.clone();
        let waiter = std::thread::spawn(move || {
            let _l = SwarmsLock::acquire(&dir2).unwrap();
            tx.send(()).unwrap();
        });
        assert!(rx.recv_timeout(std::time::Duration::from_millis(300)).is_err(), "waits while held");
        drop(first);
        rx.recv_timeout(std::time::Duration::from_secs(5)).expect("taken once let go");
        waiter.join().unwrap();
        assert!(dir.join(".swarms.lock").exists(), "never deleted");
        // Eight threads, fifty increments each, read-modify-write under the lock.
        let counter = dir.join("counter");
        std::fs::write(&counter, "0").unwrap();
        let hs: Vec<_> = (0..8)
            .map(|_| {
                let (dir, counter) = (dir.clone(), counter.clone());
                std::thread::spawn(move || {
                    for _ in 0..50 {
                        let _l = SwarmsLock::acquire(&dir).unwrap();
                        let n: u64 = std::fs::read_to_string(&counter).unwrap().parse().unwrap();
                        std::fs::write(&counter, (n + 1).to_string()).unwrap();
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        assert_eq!(std::fs::read_to_string(&counter).unwrap(), "400");
    }

    /// Fix plan I (F43, F48): `swarm rotate-secret` moves the secret on; a control-only credential
    /// carries no secret (a use one does); a guest whose credential lapses moves the secret on, once.
    #[test]
    fn the_secret_moves_on_demand_and_when_a_guest_lapses_and_control_carries_none() {
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let t = now_unix_ms();
        let e0 = rotate_secret_now(owner.path(), &swarm, t).unwrap();
        assert_eq!(rotate_secret_now(owner.path(), &swarm, t + 1).unwrap(), e0 + 1);
        let (ctl, user) = (an_identity(), an_identity());
        let c = approve_member_with_caps(owner.path(), &swarm, &build_enrollment_request(&ctl, &swarm, "c", t).unwrap().magnet, "c", 3600, CAP_CONTROL, t).unwrap().credential;
        assert!(c.sealed_secret.is_empty(), "control only: no secret");
        let u = approve_member(owner.path(), &swarm, &build_enrollment_request(&user, &swarm, "u", t).unwrap().magnet, "u", 3600, t).unwrap().credential;
        assert!(!u.sealed_secret.is_empty(), "a member who uses the swarm: the secret");
        // A guest: when its credential lapses, the secret moves on, once.
        set_member_renewable(owner.path(), &swarm, &our_pk(&user), false).unwrap();
        let epoch = read_swarm(owner.path(), &swarm).unwrap().unwrap().secret_epoch;
        ensure_own_credentials(owner.path(), None, None, t + 1_000);
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().secret_epoch, epoch, "not yet lapsed");
        ensure_own_credentials(owner.path(), None, None, u.expires_at);
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().secret_epoch, epoch + 1, "lapsed: moved on");
        ensure_own_credentials(owner.path(), None, None, u.expires_at + 60_000);
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().secret_epoch, epoch + 1, "once");
        // A member (renewable) that lapses doesn't move it.
        let other = an_identity();
        let o = approve_member(owner.path(), &swarm, &build_enrollment_request(&other, &swarm, "o", t).unwrap().magnet, "o", 3600, t).unwrap().credential;
        ensure_own_credentials(owner.path(), None, None, o.expires_at + 1);
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().secret_epoch, epoch + 1);
    }

    /// Fix plan I (D5): export, wipe, import on a new machine: it signs nothing (credentials, lists,
    /// invites, the catalogue; enrollments are told to wait) until two sources have answered; then it
    /// resumes past what they reported, a key revoked after the backup kept refused, the secret one
    /// past the highest epoch; invite codes weren't in the backup; a later rotation marks the backup
    /// stale; for a lost machine, its old keys are revoked and the root rotated.
    #[test]
    fn a_swarm_restores_from_a_backup_and_signs_nothing_until_caught_up() {
        use openhydra_network::swarm_enroll::EnrollStatus;
        let pass = "copper lantern orbit meadow";
        let old = tempfile::tempdir().unwrap();
        let swarm = create_swarm(old.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let t = now_unix_ms();
        let node = an_identity().libp2p_peer_id.to_string();
        create_invite(old.path(), &swarm, &node, &[], HOUR * 1000, true, DEFAULT_MEMBER_CAPS, 0, 5, t).unwrap();
        catalogue_change(old.path(), &swarm, vec![parse_catalogue_entry("m").unwrap()], &[], t).unwrap();
        let (own_c, own_p) = (an_identity(), an_identity());
        ensure_own_credentials(old.path(), Some(&own_c), Some(&own_p), t);
        assert!(export_backup(old.path(), &swarm, "weak", t).is_err(), "a weak passphrase");
        let backup = export_backup(old.path(), &swarm, pass, t).unwrap();
        assert!(!read_swarm(old.path(), &swarm).unwrap().unwrap().to_view().backup_stale);
        // After the backup, on the old machine: a member revoked (the list and the secret move on).
        let x = an_identity();
        approve_member(old.path(), &swarm, &build_enrollment_request(&x, &swarm, "x", t).unwrap().magnet, "x", 3600, t).unwrap();
        revoke_member(old.path(), &swarm, &our_pk(&x)).unwrap();
        let net = read_swarm(old.path(), &swarm).unwrap().unwrap();
        assert!(net.to_view().backup_stale, "a rotation since: stale");

        // A new machine; the wrong passphrase first.
        let new = tempfile::tempdir().unwrap();
        assert!(import_backup(new.path(), &backup, "copper lantern orbit meadoW", false).is_err());
        let v = import_backup(new.path(), &backup, pass, true).unwrap();
        assert!(v.restoring);
        assert!(import_backup(new.path(), &backup, pass, true).is_err(), "already here");
        let rec = read_swarm(new.path(), &swarm).unwrap().unwrap();
        assert!(rec.invites.is_empty(), "invite codes aren't in a backup");
        // Signs nothing meanwhile.
        let y = an_identity();
        assert!(approve_member(new.path(), &swarm, &build_enrollment_request(&y, &swarm, "y", t).unwrap().magnet, "y", 3600, t).unwrap_err().contains("being restored"));
        assert!(revoke_member(new.path(), &swarm, &our_pk(&y)).is_err());
        assert!(create_invite(new.path(), &swarm, &node, &[], HOUR * 1000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).is_err());
        assert!(catalogue_change(new.path(), &swarm, vec![parse_catalogue_entry("n").unwrap()], &[], t).is_err());
        assert_eq!(ensure_own_credentials(new.path(), Some(&an_identity()), None, t), 0, "no own credentials yet");
        let code = openhydra_network::swarm_enroll::Invite::from_magnet(&create_invite(old.path(), &swarm, &node, &[], HOUR * 1000, true, DEFAULT_MEMBER_CAPS, 0, 5, t).unwrap()).unwrap().code;
        let j = an_identity();
        // Review 8 Dec (#7): an invite the restored record doesn't hold (invites aren't backed up):
        // the one refusal, not "restoring".
        let r = handle_enroll(new.path(), one_key_join(&swarm, &j, &code, &node, t), &node, &j.libp2p_peer_id.to_string(), t);
        assert_eq!((r.status, r.message.as_str()), (EnrollStatus::Refused, "not approved"));

        // What the network holds (the old machine's newest), from one source: not enough.
        let mut f = RestoreFindings {
            bootstraps: 0,
            members: 4,
            lists: net.revocations.parts.clone(),
            keysets: net.keychain.sets.clone(),
            epoch: net.secret_epoch,
            catalogue: net.catalogue.clone(),
        };
        assert!(!finish_restore(new.path(), &swarm, &f, t + 1).unwrap(), "members alone");
        f.bootstraps = 1;
        assert!(!finish_restore(new.path(), &swarm, &f, t + 1).unwrap(), "one bootstrap and members");
        let waiting = read_swarm(new.path(), &swarm).unwrap().unwrap();
        assert!(waiting.restore_pending);
        assert_eq!(waiting.to_view().restore_heard, Some(RestoreHeard { bootstraps: 1, members: 4, at_ms: t + 1 }));
        f.bootstraps = 2;
        assert!(finish_restore(new.path(), &swarm, &f, t + 2).unwrap());
        let r = read_swarm(new.path(), &swarm).unwrap().unwrap();
        assert!(!r.restore_pending);
        assert!(r.restore_heard.is_none());
        assert!(r.revoked.contains(&our_pk(&x)), "the revocation made after the backup, kept");
        assert!(r.revocations.version() > net.revocations.version(), "its list past the one seen");
        assert!(r.secret_epoch > net.secret_epoch, "the secret past the highest epoch");
        assert!(r.catalogue.as_ref().unwrap().version > net.catalogue.as_ref().unwrap().version);
        // Lost machine: its old keys revoked, the root rotated.
        for k in [&own_c, &own_p] {
            assert!(r.revoked.contains(&our_pk(k)), "the lost machine's key");
        }
        assert!(r.root_secret.is_some(), "a new root");
        // It signs again.
        approve_member(new.path(), &swarm, &build_enrollment_request(&y, &swarm, "y", t).unwrap().magnet, "y", 3600, t + 3).unwrap();
    }

    /// Fix plan J (F44, Sam 3 Dec 2026): approving a member again, by a pasted request or online,
    /// keeps the claims its record holds; the owner's later change to them still takes.
    #[test]
    fn approving_again_keeps_a_members_claims() {
        use openhydra_network::swarm_enroll::Invite;
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let t = now_unix_ms();
        let m = an_identity();
        let paste = || approve_member(owner.path(), &swarm, &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap().credential;
        paste();
        let claims = MemberClaims { teams: vec!["research".into()], models: vec!["qwen3:8b".into()], ..Default::default() };
        set_member_claims(owner.path(), &swarm, &our_pk(&m), claims.clone()).unwrap();
        // Approved again from a pasted request: the claims stay, on the record and the credential.
        let again = paste();
        assert_eq!(MemberClaims::of(&again), claims);
        verify_credential(&again, t + 1, &BTreeSet::new()).unwrap();
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert_eq!(rec.members.iter().find(|x| x.member_public_key == our_pk(&m)).unwrap().claims, claims);
        // Approved again online (a pending request): the same.
        let node = an_identity().libp2p_peer_id.to_string();
        let code = Invite::from_magnet(&create_invite(owner.path(), &swarm, &node, &[], HOUR * 1000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap()).unwrap().code;
        handle_enroll(owner.path(), one_key_join(&swarm, &m, &code, &node, t), &node, &m.libp2p_peer_id.to_string(), t);
        let online = approve_pending(owner.path(), &swarm, &our_pk(&m), None, 3600, t).unwrap();
        assert_eq!(MemberClaims::of(&online), claims);
        // The owner overrides them: the next approval carries the new ones.
        let fewer = MemberClaims { teams: vec!["ops".into()], ..Default::default() };
        set_member_claims(owner.path(), &swarm, &our_pk(&m), fewer.clone()).unwrap();
        assert_eq!(MemberClaims::of(&paste()), fewer);
    }

    /// A group is renamed on this node only (a trimmed, bounded, single-line name), and the member
    /// view says who is a guest.
    #[test]
    fn a_group_is_renamed_and_the_view_says_who_is_a_guest() {
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        rename_swarm(owner.path(), &swarm, "  Roberts family  ").unwrap();
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().label, "Roberts family");
        for bad in ["", "   ", "two\nlines", &"x".repeat(MAX_SWARM_LABEL_CHARS + 1)] {
            assert!(rename_swarm(owner.path(), &swarm, bad).is_err(), "{bad:?}");
        }
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().label, "Roberts family", "a refused name changes nothing");
        assert!(rename_swarm(owner.path(), "no-such-swarm", "x").is_err());
        // Making a group follows the same rule as renaming one.
        for bad in ["", "   ", "two\nlines", &"x".repeat(MAX_SWARM_LABEL_CHARS + 1)] {
            assert!(create_swarm(owner.path(), bad, 1_000).is_err(), "{bad:?}");
        }
        assert_eq!(create_swarm(owner.path(), &format!("  {}  ", "y".repeat(MAX_SWARM_LABEL_CHARS)), 1_000).unwrap().label, "y".repeat(MAX_SWARM_LABEL_CHARS));
        let t = now_unix_ms();
        let user = an_identity();
        approve_member(owner.path(), &swarm, &build_enrollment_request(&user, &swarm, "laptop", t).unwrap().magnet, "laptop", 3600, t).unwrap();
        let members = |d: &Path| read_swarm(d, &swarm).unwrap().unwrap().to_view().members;
        assert!(members(owner.path())[0].renewable, "a member's pass renews by itself");
        set_member_renewable(owner.path(), &swarm, &our_pk(&user), false).unwrap();
        assert!(!members(owner.path())[0].renewable, "a guest's doesn't");
    }

    /// The Network view's "Groups in common": a member's node is found in the groups its owner
    /// owns; a revoked one isn't; a stranger shares none.
    #[test]
    fn groups_in_common_are_found_from_this_computers_own_records() {
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Roberts family", 1_000).unwrap().swarm_public_key;
        create_swarm(owner.path(), "Work", 2_000).unwrap();
        let t = now_unix_ms();
        let (user, stranger) = (an_identity(), an_identity());
        approve_member(owner.path(), &swarm, &build_enrollment_request(&user, &swarm, "laptop", t).unwrap().magnet, "laptop", 3600, t).unwrap();
        let found = groups_with_peer(owner.path(), &user.libp2p_peer_id.to_string()).unwrap();
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!((found[0].label.as_str(), found[0].their_role), ("Roberts family", "member"));
        assert_eq!(found[0].fingerprint, key_fingerprint(&swarm));
        assert!(groups_with_peer(owner.path(), &stranger.libp2p_peer_id.to_string()).unwrap().is_empty());
        assert!(groups_with_peer(owner.path(), "not a peer id").unwrap().is_empty());
        assert!(groups_with_peer(&owner.path().join("missing"), "x").unwrap().is_empty(), "no groups folder: none");
        revoke_member(owner.path(), &swarm, &our_pk(&user)).unwrap();
        assert!(groups_with_peer(owner.path(), &user.libp2p_peer_id.to_string()).unwrap().is_empty(), "revoked: no longer in common");
    }

    /// Fix plan J (F28): a stranger probing whether a node owns a swarm gets the same answer from a
    /// node that owns it and one that doesn't, whatever it sends: a wrong code, a revoked key, a poll.
    #[test]
    fn a_probe_cant_tell_whether_a_node_owns_a_swarm() {
        use openhydra_network::swarm_enroll::EnrollWire;
        let (owner, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        create_swarm(other.path(), "Other", 1_000).unwrap();
        let node = an_identity().libp2p_peer_id.to_string();
        let t = now_unix_ms();
        create_invite(owner.path(), &swarm, &node, &[], HOUR * 1000, true, DEFAULT_MEMBER_CAPS, 0, 5, t).unwrap();
        let prober = an_identity();
        let pp = prober.libp2p_peer_id.to_string();
        let revoked = an_identity();
        revoke_member(owner.path(), &swarm, &our_pk(&revoked)).unwrap();
        let probes: Vec<(openhydra_network::swarm_enroll::EnrollWire, String)> = vec![
            (one_key_join(&swarm, &prober, "00112233", &node, t), pp.clone()),
            (one_key_join(&swarm, &revoked, "00112233", &node, t), revoked.libp2p_peer_id.to_string()),
            (EnrollWire::Poll { swarm_public_key: swarm.clone(), member_keys: vec![our_pk(&prober)] }, pp.clone()),
        ];
        for (i, (w, from)) in probes.into_iter().enumerate() {
            let a = handle_enroll(owner.path(), w.clone(), &node, &from, t);
            let b = handle_enroll(other.path(), w, &node, &from, t);
            assert_eq!((a.status, a.message.clone()), (b.status, b.message), "probe {i}");
            assert_eq!(a.message, "not approved", "probe {i}");
        }
    }

    /// Fix plan G (Sam, 2 Dec 2026): a member with no device (approved from a pasted request, or a
    /// record from before devices) is its own device: revoking, approving or denying it touches it
    /// alone, never other records without a device, and never a real device's keys.
    #[test]
    fn a_record_without_a_device_is_revoked_approved_and_denied_alone() {
        use openhydra_network::swarm_enroll::{EnrollStatus, Invite};
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let node = an_identity().libp2p_peer_id.to_string();
        let t = now_unix_ms();
        let paste = |who: &Identity| approve_member(owner.path(), &swarm, &build_enrollment_request(who, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap();
        let (a, b) = (an_identity(), an_identity());
        paste(&a);
        paste(&b);
        // A real device of two keys, joined online.
        let member_dir = tempfile::tempdir().unwrap();
        let auto = create_invite(owner.path(), &swarm, &node, &[], HOUR * 1000, true, DEFAULT_MEMBER_CAPS, 0, 1, t).unwrap();
        let (c, p) = (an_identity(), an_identity());
        request_join(member_dir.path(), &auto, &c, Some(&p), None, "laptop", t).unwrap();
        let join = read_swarm(member_dir.path(), &swarm).unwrap().unwrap().join.unwrap();
        assert_eq!(handle_enroll(owner.path(), join_wire(&join, &node, &c, t), &node, &c.libp2p_peer_id.to_string(), t).status, EnrollStatus::Approved);
        // And three requests waiting from before devices (no device recorded).
        let waiting: Vec<Identity> = (0..3).map(|_| an_identity()).collect();
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        for w in &waiting {
            rec.pending.push(PendingRequest { request: build_enrollment_request(w, &swarm, "old", t).unwrap().request, role: "both".into(), received_at: t, code: String::new(), from_peer: w.libp2p_peer_id.to_string(), device: String::new(), invite: String::new(), invite_caps: None });
        }
        write_swarm(owner.path(), &rec).unwrap();
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert!(rec.members.iter().filter(|m| m.member_public_key == our_pk(&a) || m.member_public_key == our_pk(&b)).all(|m| m.device.is_empty()));
        assert_eq!(rec.to_view().members.len(), 3, "a, b, and the device: one row each");
        assert_eq!(rec.to_view().pending.len(), 3, "one row per old request");

        // Revoking a: a alone.
        revoke_member(owner.path(), &swarm, &our_pk(&a)).unwrap();
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert!(rec.revoked.contains(&our_pk(&a)));
        for k in [&b, &c, &p] {
            assert!(!rec.revoked.contains(&our_pk(k)), "only a");
        }
        assert_eq!(rec.members.iter().filter(|m| !m.is_active()).count(), 1);
        // Denying one old request: that one alone; approving another: that one alone.
        deny_pending(owner.path(), &swarm, &our_pk(&waiting[0])).unwrap();
        approve_pending(owner.path(), &swarm, &our_pk(&waiting[1]), None, 3600, t).unwrap();
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert_eq!(rec.pending.len(), 1);
        assert_eq!(rec.pending[0].request.member_public_key, our_pk(&waiting[2]), "the third still waits");
        assert_eq!(rec.denied.iter().filter(|(k, _)| *k == our_pk(&waiting[0])).count(), 1);
        assert!(!rec.denied.iter().any(|(k, _)| *k == our_pk(&waiting[1]) || *k == our_pk(&waiting[2])));
        assert!(rec.members.iter().any(|m| m.member_public_key == our_pk(&waiting[1]) && m.is_active()));
        // The real device still revokes as one.
        revoke_member(owner.path(), &swarm, &our_pk(&p)).unwrap();
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert!(rec.revoked.contains(&our_pk(&c)) && rec.revoked.contains(&our_pk(&p)));
        assert!(!rec.revoked.contains(&our_pk(&b)) && !rec.revoked.contains(&our_pk(&waiting[1])));
        let _ = Invite::from_magnet(&auto).unwrap();
    }

    /// Fix plan G (D6): a renewal is the device's (its statement, as the owner recorded it) or the
    /// key's own; nobody renews another member's credential, and a key approved on its own can't
    /// claim a device by making a statement afterwards.
    #[test]
    fn a_renewal_is_only_the_devices_or_the_keys_own() {
        use openhydra_network::swarm_enroll::{code_hash, sign_device_renew, sign_renew, DeviceStatement, EnrollStatus};
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let me = "owner-node";
        let t = now_unix_ms();
        let approve = |who: &Identity| approve_member(owner.path(), &swarm, &build_enrollment_request(who, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap().credential;
        let (victim, attacker) = (an_identity(), an_identity());
        let (vc, ac) = (approve(&victim), approve(&attacker));
        // The attacker asks for the victim's credential, proving with its own key: refused.
        let mut w = sign_renew(ac.clone(), me, t, &attacker.keypair).unwrap();
        if let openhydra_network::swarm_enroll::EnrollWire::Renew { credentials, .. } = &mut w {
            credentials[0] = vc.clone();
        }
        assert_eq!(handle_enroll(owner.path(), w, me, &attacker.libp2p_peer_id.to_string(), t).status, EnrollStatus::Refused);
        // A key approved on its own, with a statement it made itself: not a device the owner knows.
        let second = an_identity();
        let st = DeviceStatement::sign(&swarm, &code_hash(&swarm, "00"), t, &[&attacker.keypair, &second.keypair]).unwrap();
        let w = sign_device_renew(vec![ac.clone()], st, me, t, &attacker.keypair).unwrap();
        assert_eq!(handle_enroll(owner.path(), w, me, &attacker.libp2p_peer_id.to_string(), t).status, EnrollStatus::Refused);
        // Its own renewal, by its own key: taken.
        let r = handle_enroll(owner.path(), sign_renew(ac, me, t, &attacker.keypair).unwrap(), me, &attacker.libp2p_peer_id.to_string(), t);
        assert_eq!(r.status, EnrollStatus::Approved, "{}", r.message);
    }

    /// Online enrollment (2 Dec 2026): an invite approved by hand and one set to approve on its own;
    /// polling; a wrong or expired code; renewal, and none for a revoked member. With the review's
    /// rules (2 Dec): an invite is needed, Control isn't granted online, a waiting credential goes only
    /// to whoever asked, a self-approving invite is used up, a turned-down device stays turned down, a
    /// revoke moves the secret, and a renewal grants no more than the owner's record. Fix plan G (D6):
    /// one device, its keys approved and revoked together; a join without a statement refused.
    #[test]
    fn online_enrollment_by_hand_by_code_and_renewal() {
        use openhydra_network::swarm_enroll::{sign_renew, EnrollStatus, EnrollWire, Invite};
        let owner = tempfile::tempdir().unwrap();
        let member_dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let owner_node = an_identity().libp2p_peer_id.to_string();
        let me = owner_node.as_str();
        let t = now_unix_ms();
        let by_hand = create_invite(owner.path(), &swarm, &owner_node, &["/ip4/203.0.113.4/tcp/4001".into()], HOUR * 1000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap();
        let (consumer, provider) = (an_identity(), an_identity());
        let gateway = consumer.libp2p_peer_id.to_string();
        // The member saves its join (two keys: consume and provide), bound into one device.
        let view = request_join(member_dir.path(), &by_hand, &consumer, Some(&provider), None, "Sam's laptop", t).unwrap();
        assert_eq!(view.role, SwarmRole::Member);
        let rec = read_swarm(member_dir.path(), &swarm).unwrap().unwrap();
        assert_eq!(rec.owner_peer_id, owner_node);
        let join = rec.join.clone().unwrap();
        assert_eq!(join.roles, vec!["consume".to_string(), "provide".to_string()]);
        assert!(join.code.is_empty(), "the code itself isn't kept to send");
        assert_eq!(join.statement.as_ref().unwrap().keys.len(), 2);
        let wire = join_wire(&join, me, &consumer, t);
        // Without a statement (an older member): refused (nobody without an invite fills the list).
        let bare = EnrollWire::Join { requests: join.requests.clone(), roles: join.roles.clone(), statement: None, proof: None };
        assert_eq!(handle_enroll(owner.path(), bare, me, &gateway, t).status, EnrollStatus::Refused);
        // Asking for rig control online: refused.
        let EnrollWire::Join { statement, proof, .. } = wire.clone() else { panic!() };
        let control = EnrollWire::Join { requests: vec![join.requests[0].clone()], roles: vec!["control".into()], statement, proof };
        assert_eq!(handle_enroll(owner.path(), control, me, &gateway, t).status, EnrollStatus::Refused);
        // Waits for the owner, as one device.
        assert_eq!(handle_enroll(owner.path(), wire.clone(), me, &gateway, t).status, EnrollStatus::Pending);
        assert_eq!(handle_enroll(owner.path(), wire.clone(), me, &gateway, t).status, EnrollStatus::Pending, "asking again doesn't queue it twice");
        let o = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert_eq!(o.pending.len(), 2);
        let rows = o.to_view().pending;
        assert_eq!(rows.len(), 1, "one row per device");
        assert_eq!((rows[0].keys.len(), rows[0].role.as_str()), (2, "consume + provide"));
        // The owner approves the device (either key's row does it); the member's next ask collects
        // both, and nobody else's does.
        approve_pending(owner.path(), &swarm, &o.pending[1].request.member_public_key, None, 3600, t).unwrap();
        let o = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert!(o.pending.is_empty());
        assert_eq!((o.to_view().members.len(), o.to_view().members[0].keys.len()), (1, 2), "one member row for the device");
        let keys: Vec<String> = join.requests.iter().map(|r| r.member_public_key.clone()).collect();
        let stranger = an_identity().libp2p_peer_id.to_string();
        let poll = EnrollWire::Poll { swarm_public_key: swarm.clone(), member_keys: keys.clone() };
        assert_eq!(handle_enroll(owner.path(), poll.clone(), me, &stranger, t).status, EnrollStatus::Refused, "someone else asking for them");
        let r = handle_enroll(owner.path(), join_wire(&join, me, &consumer, t + 1), me, &gateway, t + 1);
        assert_eq!(r.status, EnrollStatus::Approved, "{}", r.message);
        assert_eq!(r.credentials.len(), 2);
        assert!(r.results.iter().all(|k| k.granted) && r.results.len() == 2);
        note_declined(member_dir.path(), &swarm, &r.results);
        let n = store_online_credentials(member_dir.path(), &swarm, &r.credentials, None, &[&consumer, &provider], "", t).unwrap();
        assert_eq!(n, 2);
        let rec = read_swarm(member_dir.path(), &swarm).unwrap().unwrap();
        assert!(rec.join.is_none(), "done");
        assert!(rec.device_statement.is_some(), "kept for renewals");
        let c = rec.credential.clone().unwrap();
        assert!(c.has_capability(CAP_SERVE) && !c.has_capability(CAP_PROVIDE));
        assert!(rec.provide_credential.as_ref().unwrap().has_capability(CAP_PROVIDE));
        assert!(rec.swarm_keys().is_some(), "the secret opened");
        assert_eq!(rec.to_view().grant_note, None);
        // A credential someone else asked for isn't taken.
        let other_member = an_identity();
        let req = build_enrollment_request(&other_member, &swarm, "x", t).unwrap();
        let foreign = approve_member(owner.path(), &swarm, &req.magnet, "x", 3600, t).unwrap().credential;
        assert_eq!(store_online_credentials(member_dir.path(), &swarm, &[foreign], None, &[&consumer], "", t).unwrap(), 0);

        // An invite that approves on its own: approved at once, with what it allows at most, once.
        let auto = create_invite(owner.path(), &swarm, &owner_node, &[], HOUR * 1000, true, CAP_SERVE, 0, 1, t).unwrap();
        let code = Invite::from_magnet(&auto).unwrap().code;
        let (o1, o2) = (an_identity(), an_identity());
        let r = handle_enroll(owner.path(), one_key_join(&swarm, &o1, &code, me, t), me, &o1.libp2p_peer_id.to_string(), t);
        assert_eq!(r.status, EnrollStatus::Approved);
        assert!(r.credentials[0].has_capability(CAP_SERVE) && !r.credentials[0].has_capability(CAP_PROVIDE), "the invite allowed Consume only");
        assert_eq!(handle_enroll(owner.path(), one_key_join(&swarm, &o2, &code, me, t), me, &o2.libp2p_peer_id.to_string(), t).status, EnrollStatus::Pending, "used up: by hand now");
        // A wrong code, or the code after the invite expired: refused.
        let w = an_identity();
        let wp = w.libp2p_peer_id.to_string();
        assert_eq!(handle_enroll(owner.path(), one_key_join(&swarm, &w, &"00".repeat(16), me, t), me, &wp, t).status, EnrollStatus::Refused);
        let late = t + HOUR * 1000;
        assert_eq!(handle_enroll(owner.path(), one_key_join(&swarm, &w, &code, me, late), me, &wp, late).status, EnrollStatus::Refused);
        // Turned down: the same device's request isn't queued again.
        let d = an_identity();
        let dcode = Invite::from_magnet(&by_hand).unwrap().code;
        let dp = d.libp2p_peer_id.to_string();
        assert_eq!(handle_enroll(owner.path(), one_key_join(&swarm, &d, &dcode, me, t), me, &dp, t).status, EnrollStatus::Pending);
        deny_pending(owner.path(), &swarm, &our_pk(&d)).unwrap();
        assert_eq!(handle_enroll(owner.path(), one_key_join(&swarm, &d, &dcode, me, t), me, &dp, t).status, EnrollStatus::Refused);

        // Renewal by the device: proven by the gateway's key alone, it renews both credentials, each
        // with its own grant.
        let st = rec.device_statement.clone().unwrap();
        let both = vec![c.clone(), rec.provide_credential.clone().unwrap()];
        let renew = openhydra_network::swarm_enroll::sign_device_renew(both.clone(), st.clone(), me, t + 10_000, &consumer.keypair).unwrap();
        let r = handle_enroll(owner.path(), renew, me, &gateway, t + 10_000);
        assert_eq!(r.status, EnrollStatus::Approved, "{}", r.message);
        assert_eq!(r.credentials.len(), 2);
        let renewed_c = r.credentials.iter().find(|x| x.member_public_key == c.member_public_key).unwrap();
        assert!(renewed_c.expires_at > c.expires_at);
        assert_eq!(renewed_c.effective_capabilities(), c.effective_capabilities());
        let renewed_p = r.credentials.iter().find(|x| x.member_public_key != c.member_public_key).unwrap();
        assert!(renewed_p.has_capability(CAP_PROVIDE) && !renewed_p.has_capability(CAP_SERVE), "the provider key's own grant, no more");
        // The owner narrows a member's grant: renewing an older, wider credential gets no more.
        let wide = approve_member_with_caps(owner.path(), &swarm, &build_enrollment_request(&o1, &swarm, "o", t).unwrap().magnet, "o", 3600, DEFAULT_MEMBER_CAPS, t).unwrap().credential;
        approve_member_with_caps(owner.path(), &swarm, &build_enrollment_request(&o1, &swarm, "o", t).unwrap().magnet, "o", 3600, CAP_SERVE, t).unwrap();
        let r = handle_enroll(owner.path(), sign_renew(wide, me, t + 5_000, &o1.keypair).unwrap(), me, &o1.libp2p_peer_id.to_string(), t + 5_000);
        assert_eq!(r.status, EnrollStatus::Approved);
        assert_eq!(r.credentials[0].effective_capabilities(), CAP_SERVE, "no Provide back");
        // Revoking the device's consumer key revokes the device: no renewal for either key; and the
        // secret moved on.
        let epoch = read_swarm(owner.path(), &swarm).unwrap().unwrap().secret_epoch;
        revoke_member(owner.path(), &swarm, &c.member_public_key).unwrap();
        let o = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert_eq!(o.secret_epoch, epoch + 1, "a revoke rotates the secret");
        assert_eq!(o.prev_secrets.last().unwrap().1, epoch);
        assert!(both.iter().all(|k| o.revoked.contains(&k.member_public_key)), "both keys of the device");
        assert_eq!(o.to_view().revoked_members.len(), 1, "one revoked device");
        let renew = openhydra_network::swarm_enroll::sign_device_renew(both.clone(), st.clone(), me, t + 20_000, &consumer.keypair).unwrap();
        assert_eq!(handle_enroll(owner.path(), renew, me, &gateway, t + 20_000).status, EnrollStatus::Refused);
        let by_provider = openhydra_network::swarm_enroll::sign_device_renew(both, st, me, t + 20_000, &provider.keypair).unwrap();
        assert_eq!(handle_enroll(owner.path(), by_provider, me, &provider.libp2p_peer_id.to_string(), t + 20_000).status, EnrollStatus::Refused);
        // Someone replaying a member's renewal much later: refused (the proof is dated).
        let o1c = approve_member(owner.path(), &swarm, &build_enrollment_request(&o1, &swarm, "o", t).unwrap().magnet, "o", 3600, t).unwrap().credential;
        let renew = sign_renew(o1c, me, t, &o1.keypair).unwrap();
        assert_eq!(handle_enroll(owner.path(), renew, me, &o1.libp2p_peer_id.to_string(), t + 3_600_000).status, EnrollStatus::Refused);
    }

    /// Credentials v2 (tasks 1.2, 1.7): with an issuing key, new credentials are signed by it and
    /// verify where the key set is known; requiring schema 3 refuses older credentials there.
    #[test]
    fn an_owner_issuing_key_and_the_schema_switch() {
        let owner = tempfile::tempdir().unwrap();
        let provider_dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let t = now_unix_ms();
        let (provider, member) = (an_identity(), an_identity());
        let approve = |who: &Identity| {
            let req = build_enrollment_request(who, &swarm, "m", t).unwrap();
            approve_member(owner.path(), &swarm, &req.magnet, "m", 3600, t).unwrap()
        };
        let old = approve(&member).credential;
        assert!(old.issuer_key.is_empty(), "signed by the swarm key");
        // The provider joins before the swarm uses issuing keys (pasted credential, root-signed).
        accept_credential(provider_dir.path(), &provider, &approve(&provider).magnet, "", t).unwrap();
        assert_eq!(change_keyset(owner.path(), &swarm, Some(30), None, None, None, t).unwrap(), 1);
        let new = approve(&member).credential;
        assert!(!new.issuer_key.is_empty(), "signed by the issuing key");
        // Pasted, it carries the key set (F34): accepted at once, and the key set kept. The bare
        // credential (no key set) is still refused: its signature can't be checked.
        let late = an_identity();
        let late_dir = tempfile::tempdir().unwrap();
        let approved = approve(&late);
        assert!(approved.magnet.starts_with("openhydra:cred2:"));
        accept_credential(late_dir.path(), &late, &approved.magnet, "", t).unwrap();
        assert_eq!(read_swarm(late_dir.path(), &swarm).unwrap().unwrap().keychain.sets.len(), 1);
        let bare = an_identity();
        let bare_dir = tempfile::tempdir().unwrap();
        assert!(accept_credential(bare_dir.path(), &bare, &approve(&bare).credential.to_magnet().unwrap(), "", t).is_err());
        // A provider without the key set can't check it; with it, it can.
        let auth = SwarmAuthorizer::new(provider_dir.path().to_path_buf());
        let peer = member.libp2p_peer_id.to_string();
        assert!(auth.authorize(Some(&new), &peer, t + 1).is_err());
        let chain = read_swarm(owner.path(), &swarm).unwrap().unwrap().keychain;
        apply_fetched_lists(provider_dir.path(), &swarm, &chain.sets, &[]).unwrap();
        auth.authorize(Some(&new), &peer, t + 1).unwrap();
        auth.authorize(Some(&old), &peer, t + 1).unwrap();
        // Only credentials v2 from now on: the old one is refused, the new one isn't.
        assert_eq!(change_keyset(owner.path(), &swarm, None, None, None, Some(3), t).unwrap(), 2);
        let chain = read_swarm(owner.path(), &swarm).unwrap().unwrap().keychain;
        apply_fetched_lists(provider_dir.path(), &swarm, &chain.sets, &[]).unwrap();
        let legacy = sign_credential_with_secret_hex(
            MembershipCredential::new_unsigned(our_pk(&member), "", "Acme", t, t + 3_600_000),
            read_swarm(owner.path(), &swarm).unwrap().unwrap().group_secret_key.as_deref().unwrap(),
        )
        .unwrap();
        assert!(matches!(auth.authorize(Some(&legacy), &peer, t + 1), Err(AuthzError::NotAuthorized(MembershipError::SchemaTooOld { .. }))));
        auth.authorize(Some(&new), &peer, t + 1).unwrap();
    }

    /// Two writers at once (the app revoking while a provider records a fetched list): both changes
    /// survive, where a stale write used to undo the other.
    #[test]
    fn concurrent_writers_dont_undo_each_other() {
        let dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(dir.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let members: Vec<Identity> = (0..8).map(|_| an_identity()).collect();
        let reqs: Vec<String> = members.iter().map(|m| build_enrollment_request(m, &swarm, "m", 2_000).unwrap().magnet).collect();
        std::thread::scope(|sc| {
            for r in &reqs {
                let (d, sw) = (dir.path(), swarm.clone());
                sc.spawn(move || approve_member(d, &sw, r, "m", HOUR, 3_000).unwrap());
            }
            let d = dir.path();
            sc.spawn(move || {
                for _ in 0..8 {
                    ensure_own_credentials(d, Some(&an_identity()), None, 3_000);
                }
            });
        });
        let rec = read_swarm(dir.path(), &swarm).unwrap().unwrap();
        assert_eq!(rec.members.len(), 8, "every approval kept");
        assert!(rec.credential.is_some());
        // The lock is let go (its file stays: fix plan I, D9): taken again at once.
        let start = std::time::Instant::now();
        drop(SwarmsLock::acquire(dir.path()).unwrap());
        assert!(start.elapsed() < std::time::Duration::from_secs(1), "the lock is let go");
    }

    #[test]
    fn the_owner_issues_its_own_credentials_and_renews_them() {
        let dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(dir.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let (consumer, provider) = (an_identity(), an_identity());
        assert_eq!(ensure_own_credentials(dir.path(), Some(&consumer), Some(&provider), 2_000), 1);
        let rec = read_swarm(dir.path(), &swarm).unwrap().unwrap();
        let c = rec.credential.clone().unwrap();
        let p = rec.provide_credential.clone().unwrap();
        assert!(c.has_capability(CAP_SERVE) && !c.has_capability(CAP_PROVIDE));
        assert!(p.has_capability(CAP_PROVIDE));
        assert_eq!(c.member_public_key, our_pk(&consumer));
        assert_eq!(p.member_public_key, our_pk(&provider));
        verify_credential(&c, 3_000, &BTreeSet::new()).unwrap();
        // Nothing to do while they're fresh; renewed once less than a fifth is left.
        assert_eq!(ensure_own_credentials(dir.path(), Some(&consumer), Some(&provider), 3_000), 0);
        let late = 2_000 + OWN_CREDENTIAL_TTL_MS * 9 / 10;
        assert_eq!(ensure_own_credentials(dir.path(), Some(&consumer), Some(&provider), late), 1);
        assert!(read_swarm(dir.path(), &swarm).unwrap().unwrap().credential.unwrap().expires_at > c.expires_at);
        // The owner's gateway now has a credential to present for its own swarm.
        assert!(CredentialStore::new(dir.path().to_path_buf()).credential_for_swarm(&swarm, late + 1).is_some());
    }

    #[test]
    fn an_older_swarm_gets_its_secret_and_v3_credentials() {
        let dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(dir.path(), "Old", 1_000).unwrap().swarm_public_key;
        // As a swarm made before v2: no secret.
        let mut rec = read_swarm(dir.path(), &swarm).unwrap().unwrap();
        rec.swarm_secret = None;
        rec.secret_epoch = 0;
        write_swarm(dir.path(), &rec).unwrap();
        let member = an_identity();
        let req = build_enrollment_request(&member, &swarm, "m", 2_000).unwrap();
        let approved = approve_member(dir.path(), &swarm, &req.magnet, "m", HOUR, 3_000).unwrap();
        assert_eq!(approved.credential.schema_version, 3);
        assert_eq!(approved.credential.secret_epoch, 1);
        assert!(!approved.credential.sealed_secret.is_empty());
        assert!(read_swarm(dir.path(), &swarm).unwrap().unwrap().swarm_secret.is_some());
    }

    // ── M5 dedicated control identity: two-credential storage + routing ──

    /// Owner issues a credential granting exactly `caps` to `member`'s key, in swarm `swarm_pk`.
    fn issue_credential(
        owner_dir: &Path,
        swarm_pk: &str,
        member: &Identity,
        caps: u32,
    ) -> ApprovedCredential {
        let req = build_enrollment_request(member, swarm_pk, "m", 2_000).unwrap();
        approve_member_with_caps(owner_dir, swarm_pk, &req.magnet, "m", 24 * HOUR, caps, 3_000).unwrap()
    }

    #[test]
    fn accept_routes_a_control_only_credential_to_its_own_slot() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member_dir = tempfile::tempdir().unwrap();
        let consumer = an_identity();
        let control = an_identity();
        let swarm = create_swarm(owner_dir.path(), "Home rig", 1_000).unwrap();
        let swarm_pk = swarm.swarm_public_key.clone();

        // Serve credential on the consumer key → lands in `credential`; not control-capable yet.
        let serve = issue_credential(owner_dir.path(), &swarm_pk, &consumer, CAP_SERVE);
        let v1 = accept_credential(member_dir.path(), &consumer, &serve.magnet, "", 4_000).unwrap();
        assert!(!v1.member_can_control, "serve-only member cannot control");
        assert!(v1.control_credential_expires_at.is_none());

        // Control credential on a DIFFERENT control key → lands in `control_credential`, keeps serve.
        let ctl = issue_credential(owner_dir.path(), &swarm_pk, &control, CAP_CONTROL);
        let v2 = accept_credential(member_dir.path(), &control, &ctl.magnet, "", 5_000).unwrap();
        assert!(v2.member_can_control, "now holds a control credential");
        assert!(v2.control_credential_expires_at.is_some());

        // Both persist, each bound to its own key.
        let rec = read_swarm(member_dir.path(), &swarm_pk).unwrap().unwrap();
        assert_eq!(rec.credential.as_ref().unwrap().member_public_key, our_pk(&consumer));
        assert_eq!(rec.control_credential.as_ref().unwrap().member_public_key, our_pk(&control));
        // control_credential_for returns the dedicated control credential (bound to the control key).
        let got = control_credential_for(member_dir.path(), &swarm_pk).unwrap();
        assert_eq!(got.member_public_key, our_pk(&control));
        assert!(got.has_capability(CAP_CONTROL) && !got.has_capability(CAP_SERVE));
    }

    #[test]
    fn control_credential_for_errors_for_a_serve_only_member() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member_dir = tempfile::tempdir().unwrap();
        let consumer = an_identity();
        let swarm = create_swarm(owner_dir.path(), "Home rig", 1_000).unwrap();
        let serve = issue_credential(owner_dir.path(), &swarm.swarm_public_key, &consumer, CAP_SERVE);
        accept_credential(member_dir.path(), &consumer, &serve.magnet, "", 4_000).unwrap();
        let err = control_credential_for(member_dir.path(), &swarm.swarm_public_key).unwrap_err();
        assert!(err.contains("no control credential"), "got: {err}");
        assert!(!list_swarms(member_dir.path()).unwrap()[0].member_can_control);
    }

    #[test]
    fn control_credential_for_falls_back_to_a_dual_cap_serve_credential() {
        // Inc D transitional fallback: a legacy M5 credential (CAP_SERVE|CAP_CONTROL on the consumer
        // key) lands in `credential`, yet still authorises control until a dedicated one is enrolled.
        let owner_dir = tempfile::tempdir().unwrap();
        let member_dir = tempfile::tempdir().unwrap();
        let consumer = an_identity();
        let swarm = create_swarm(owner_dir.path(), "Home rig", 1_000).unwrap();
        let dual =
            issue_credential(owner_dir.path(), &swarm.swarm_public_key, &consumer, CAP_SERVE | CAP_CONTROL);
        accept_credential(member_dir.path(), &consumer, &dual.magnet, "", 4_000).unwrap();
        let rec = read_swarm(member_dir.path(), &swarm.swarm_public_key).unwrap().unwrap();
        assert!(rec.control_credential.is_none(), "dual-cap cred stays in the serve slot");
        assert!(rec.credential.as_ref().unwrap().has_capability(CAP_CONTROL));
        let got = control_credential_for(member_dir.path(), &swarm.swarm_public_key).unwrap();
        assert_eq!(got.member_public_key, our_pk(&consumer));
        assert!(
            list_swarms(member_dir.path()).unwrap()[0].member_can_control,
            "fallback makes a dual-cap member control-capable"
        );
    }

    #[test]
    fn accepting_a_control_credential_bound_to_another_key_is_refused() {
        // The accept binding check (Inc E concern) still fires for control credentials: a control
        // credential minted for one key can't be stored by a node holding a different key.
        let owner_dir = tempfile::tempdir().unwrap();
        let attacker_dir = tempfile::tempdir().unwrap();
        let control = an_identity();
        let attacker = an_identity();
        let swarm = create_swarm(owner_dir.path(), "Home rig", 1_000).unwrap();
        let ctl = issue_credential(owner_dir.path(), &swarm.swarm_public_key, &control, CAP_CONTROL);
        let err = accept_credential(attacker_dir.path(), &attacker, &ctl.magnet, "", 4_000).unwrap_err();
        assert!(err.contains("not valid for this node"), "got: {err}");
    }

    #[test]
    fn control_identity_for_picks_the_dedicated_control_key() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member_dir = tempfile::tempdir().unwrap();
        let keys = tempfile::tempdir().unwrap();
        let consumer_path = keys.path().join("desktop-consumer.key");
        let control_path = keys.path().join("desktop-control.key");
        let consumer = Identity::load_or_create(&consumer_path).unwrap();
        let control = Identity::load_or_create(&control_path).unwrap();
        let swarm = create_swarm(owner_dir.path(), "Home rig", 1_000).unwrap();
        let pk = swarm.swarm_public_key.clone();
        let serve = issue_credential(owner_dir.path(), &pk, &consumer, CAP_SERVE);
        accept_credential(member_dir.path(), &consumer, &serve.magnet, "", 4_000).unwrap();
        let ctl = issue_credential(owner_dir.path(), &pk, &control, CAP_CONTROL);
        accept_credential(member_dir.path(), &control, &ctl.magnet, "", 5_000).unwrap();
        // A dedicated control credential → dial as the CONTROL key (the B6 fix).
        let chosen =
            control_identity_for(member_dir.path(), &pk, &[control_path.clone(), consumer_path.clone()])
                .unwrap();
        assert_eq!(chosen, control_path);
    }

    #[test]
    fn control_identity_for_falls_back_to_the_consumer_key_without_creating_a_control_key() {
        let owner_dir = tempfile::tempdir().unwrap();
        let member_dir = tempfile::tempdir().unwrap();
        let keys = tempfile::tempdir().unwrap();
        let consumer_path = keys.path().join("desktop-consumer.key");
        let control_path = keys.path().join("desktop-control.key"); // intentionally never created
        let consumer = Identity::load_or_create(&consumer_path).unwrap();
        let swarm = create_swarm(owner_dir.path(), "Home rig", 1_000).unwrap();
        let pk = swarm.swarm_public_key.clone();
        let dual = issue_credential(owner_dir.path(), &pk, &consumer, CAP_SERVE | CAP_CONTROL);
        accept_credential(member_dir.path(), &consumer, &dual.magnet, "", 4_000).unwrap();
        // The absent control-key candidate is skipped; the dual-cap cred is bound to the consumer key.
        let chosen =
            control_identity_for(member_dir.path(), &pk, &[control_path.clone(), consumer_path.clone()])
                .unwrap();
        assert_eq!(chosen, consumer_path);
        assert!(!control_path.exists(), "probing candidates must not create a key file");
    }

    /// Fix plan D4: the published list leaves out a key whose credentials can no longer verify; the
    /// owner's own set keeps it, so it still can't join again. A key the owner never approved, in a
    /// swarm without issuing keys, has no bound: kept on the list for good.
    /// Fix plan B: a long list's part 0 holds the newest revocations.
    #[test]
    fn a_long_lists_first_part_holds_the_newest_revocations() {
        let dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(dir.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let old: Vec<String> = (0..300).map(|i| format!("{:064x}", i + 1)).collect();
        revoke_members(dir.path(), &swarm, &old).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let newest = format!("{:064x}", 99_999);
        revoke_member(dir.path(), &swarm, &newest).unwrap();
        let parts = read_swarm(dir.path(), &swarm).unwrap().unwrap().revocations.parts;
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].revoked_members[0], newest, "the newest first");
        assert_eq!(parts.iter().map(|p| p.revoked_members.len()).sum::<usize>(), 301);
    }

    #[test]
    fn the_published_list_is_pruned_but_the_owners_set_never_is() {
        let dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(dir.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let old = an_identity();
        let req = build_enrollment_request(&old, &swarm, "old", 1_000).unwrap();
        // Approved long ago for an hour: its credential, and the grace after it, are long over.
        approve_member(dir.path(), &swarm, &req.magnet, "old", HOUR, 1_000).unwrap();
        let stranger = our_pk(&an_identity());
        revoke_members(dir.path(), &swarm, &[our_pk(&old), stranger.clone()]).unwrap();
        let rec = read_swarm(dir.path(), &swarm).unwrap().unwrap();
        let listed = rec.revocations.revoked();
        assert!(!listed.contains(&our_pk(&old)), "pruned from the list");
        assert!(listed.contains(&stranger), "no bound known: kept");
        assert!(rec.revoked.contains(&our_pk(&old)) && rec.revoked_log[&our_pk(&old)].max_expiry > 0);
        assert_eq!(rec.revoked_log[&stranger].max_expiry, 0);
        // It still can't be approved again.
        assert!(approve_member(dir.path(), &swarm, &req.magnet, "old", HOUR, now_unix_ms()).is_err());
    }

    /// Fix plan B: the owner's next list is one past any version it holds or has seen (a list from
    /// another copy of the owner, say), so members never ignore it as old.
    #[test]
    fn the_owners_next_list_moves_past_any_version_seen() {
        let dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(dir.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let mut rec = read_swarm(dir.path(), &swarm).unwrap().unwrap();
        let group = rec.group_secret_key.clone().unwrap();
        let seen = openhydra_network::keyset::sign_revocation_parts_with_secret_hex(&swarm, 41, 1, Vec::<String>::new(), &group).unwrap();
        rec.revocations.pending = seen;
        write_swarm(dir.path(), &rec).unwrap();
        revoke_member(dir.path(), &swarm, &our_pk(&an_identity())).unwrap();
        assert_eq!(read_swarm(dir.path(), &swarm).unwrap().unwrap().revocations.version(), 42);
    }

    /// F4: a revoke moves the secret at once; more revokes within a minute of a move wait and move it
    /// once more, a minute after the last move.
    #[test]
    fn a_burst_of_revocations_moves_the_secret_twice_not_once_each() {
        let dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(dir.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let e0 = read_swarm(dir.path(), &swarm).unwrap().unwrap().secret_epoch;
        revoke_member(dir.path(), &swarm, &our_pk(&an_identity())).unwrap();
        let r = read_swarm(dir.path(), &swarm).unwrap().unwrap();
        assert_eq!(r.secret_epoch, e0 + 1);
        for _ in 0..5 {
            revoke_member(dir.path(), &swarm, &our_pk(&an_identity())).unwrap();
        }
        let r = read_swarm(dir.path(), &swarm).unwrap().unwrap();
        assert_eq!(r.secret_epoch, e0 + 1, "batched");
        assert_eq!(r.rotate_due_at, r.last_rotated_at + ROTATE_BATCH_MS);
        assert!(!rotate_if_due(dir.path(), &swarm, r.rotate_due_at - 1).unwrap());
        assert!(rotate_if_due(dir.path(), &swarm, r.rotate_due_at).unwrap());
        let r = read_swarm(dir.path(), &swarm).unwrap().unwrap();
        assert_eq!((r.secret_epoch, r.rotate_due_at), (e0 + 2, 0));
        assert_eq!(r.prev_secrets.len(), 2, "both earlier secrets kept while credentials under them may last");
    }

    /// Fix plan B: earlier secrets are kept until every credential issued under them has lapsed, 16
    /// at most.
    #[test]
    fn earlier_secrets_go_once_their_credentials_have_lapsed() {
        let dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(dir.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let mut rec = read_swarm(dir.path(), &swarm).unwrap().unwrap();
        for i in 0..20 {
            rotate_secret(&mut rec, 1_000 + i);
        }
        assert_eq!(rec.prev_secrets.len(), MAX_PREV_SECRETS);
        let lapse = *rec.prev_secret_retire.values().max().unwrap();
        rotate_secret(&mut rec, lapse + 1);
        assert_eq!(rec.prev_secrets.len(), 1, "only the one just moved off");
    }

    /// Fix plan B: an hour with nothing readable under its tag, and a member renews (its tag is no
    /// longer used); anything readable starts the hour over.
    #[test]
    fn a_member_with_nothing_readable_for_an_hour_renews() {
        let dir = tempfile::tempdir().unwrap();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let m = an_identity();
        let req = build_enrollment_request(&m, &swarm, "m", 1_000).unwrap();
        let cred = approve_member(owner.path(), &swarm, &req.magnet, "m", 24 * HOUR, 1_000).unwrap();
        accept_credential(dir.path(), &m, &cred.magnet, "", 1_500).unwrap();
        let t = 10_000_000;
        note_readable(dir.path(), &swarm, false, t);
        note_readable(dir.path(), &swarm, false, t + 3_000_000);
        let r = read_swarm(dir.path(), &swarm).unwrap().unwrap();
        assert_eq!(r.rekey_to, 0);
        note_readable(dir.path(), &swarm, false, t + 3_600_000);
        let r = read_swarm(dir.path(), &swarm).unwrap().unwrap();
        assert_eq!(r.rekey_to, r.secret_epoch + 1, "renews for the current secret");
        note_readable(dir.path(), &swarm, true, t + 3_700_000);
        assert_eq!(read_swarm(dir.path(), &swarm).unwrap().unwrap().nothing_since, 0);
    }

    /// Fix plan B: an approval carries the swarm's revocation list; a busy owner's node says "busy",
    /// with when to come back, not "refused".
    #[test]
    fn an_approval_carries_the_list_and_a_busy_node_says_so() {
        use openhydra_network::swarm_enroll::{EnrollStatus, EnrollWire};
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        revoke_member(owner.path(), &swarm, &our_pk(&an_identity())).unwrap();
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        let reply = approved_reply(&rec, Vec::new());
        assert_eq!(reply.revocations, rec.revocations.parts);
        let _held = SwarmsLock::acquire(owner.path()).unwrap();
        let poll = EnrollWire::Poll { swarm_public_key: swarm.clone(), member_keys: vec![] };
        let r = handle_enroll(owner.path(), poll, "owner-node", "12D3KooWsomeone", now_unix_ms());
        assert_eq!(r.status, EnrollStatus::Busy);
        assert!(r.retry_after_s.is_some());
    }

    /// Fix plan C (F5, F6, N5, N8): only issuing keys can be retired or revoked; a credential's
    /// expiry is cut to its issuing key's end; retiring the key leaves what it signed valid (and
    /// renewable, with the lifetime the owner granted); revoking it cuts that off.
    #[test]
    fn issuing_keys_retire_without_cutting_members_off_and_revoke_with() {
        use openhydra_network::swarm_enroll::{sign_renew, EnrollStatus};
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let t = now_unix_ms();
        // F6: not the swarm key, nor a stranger's.
        assert!(change_keyset(owner.path(), &swarm, None, Some(&swarm), None, None, t).is_err());
        assert!(change_keyset(owner.path(), &swarm, None, None, Some(&our_pk(&an_identity())), None, t).is_err());
        change_keyset(owner.path(), &swarm, Some(2), None, None, None, t).unwrap();
        let issuer = read_swarm(owner.path(), &swarm).unwrap().unwrap().issuers[0].clone();
        let member = an_identity();
        let req = build_enrollment_request(&member, &swarm, "m", t).unwrap();
        // Approved for 30 days; the issuing key ends in 2: the credential ends with it.
        let cred = approve_member(owner.path(), &swarm, &req.magnet, "m", 30 * 24 * HOUR, t).unwrap().credential;
        assert_eq!(cred.issuer_key, issuer.public_key);
        assert_eq!(cred.expires_at, issuer.not_after, "cut to the issuing key's end");
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        assert!(credential_needs_renewal(&rec, &cred, issuer.not_after - 3_600_000), "renews before the key's end");
        // Retired: new credentials come from the root, the old one still verifies and renews, for the
        // 30 days the owner granted.
        change_keyset(owner.path(), &swarm, None, Some(&issuer.public_key), None, None, t + 1).unwrap();
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        let view = rec.keychain.view().unwrap();
        let none = BTreeSet::new();
        verify_credential_with(&cred, t + 2, &Trust { revoked: &none, keys: Some(&view) }).unwrap();
        let r = handle_enroll(owner.path(), sign_renew(cred.clone(), "owner-node", t + 5, &member.keypair).unwrap(), "owner-node", &member.libp2p_peer_id.to_string(), t + 5);
        assert_eq!(r.status, EnrollStatus::Approved, "{}", r.message);
        assert!(r.credentials[0].issuer_key.is_empty(), "signed by the root now");
        assert!(r.credentials[0].expires_at >= t + 29 * 24 * 3_600_000, "the owner's grant, not the cut-short credential's");
        // Revoked: what it signed is refused, and doesn't renew.
        change_keyset(owner.path(), &swarm, Some(2), None, None, None, t + 10).unwrap();
        let issuer2 = read_swarm(owner.path(), &swarm).unwrap().unwrap().issuers.iter().find(|i| i.retired_at == 0).unwrap().clone();
        let member2 = an_identity();
        let req2 = build_enrollment_request(&member2, &swarm, "m2", t + 11).unwrap();
        let cred2 = approve_member(owner.path(), &swarm, &req2.magnet, "m2", 24 * HOUR, t + 11).unwrap().credential;
        assert_eq!(cred2.issuer_key, issuer2.public_key);
        change_keyset(owner.path(), &swarm, None, None, Some(&issuer2.public_key), None, t + 12).unwrap();
        let view = read_swarm(owner.path(), &swarm).unwrap().unwrap().keychain.view().unwrap();
        assert!(verify_credential_with(&cred2, t + 13, &Trust { revoked: &none, keys: Some(&view) }).is_err());
        let r = handle_enroll(owner.path(), sign_renew(cred2, "owner-node", t + 14, &member2.keypair).unwrap(), "owner-node", &member2.libp2p_peer_id.to_string(), t + 14);
        assert_eq!(r.status, EnrollStatus::Refused);
    }

    /// Fix plan C: a root rotation end to end. The new root signs the lists (still every revoked
    /// key), key sets and new credentials; the owner's own credentials are issued again; a member's
    /// credential from the old root renews; a provider holding the new key set refuses the old root's
    /// credentials but takes the renewed one.
    #[test]
    fn a_root_rotation_end_to_end() {
        use openhydra_network::swarm_enroll::{sign_renew, EnrollStatus};
        let owner = tempfile::tempdir().unwrap();
        let provider_dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let t = now_unix_ms();
        let (member, provider, bad) = (an_identity(), an_identity(), an_identity());
        let approve = |who: &Identity| {
            let req = build_enrollment_request(who, &swarm, "m", t).unwrap();
            approve_member(owner.path(), &swarm, &req.magnet, "m", 24 * HOUR, t).unwrap()
        };
        let old = approve(&member).credential;
        accept_credential(provider_dir.path(), &provider, &approve(&provider).magnet, "", t).unwrap();
        revoke_member(owner.path(), &swarm, &our_pk(&bad)).unwrap();
        let (own_c, own_p) = (an_identity(), an_identity());
        ensure_own_credentials(owner.path(), Some(&own_c), Some(&own_p), t);
        let before = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        let new_root = rotate_root(owner.path(), &swarm, t + 1).unwrap();
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        let view = rec.keychain.view().unwrap();
        assert_eq!(view.current_root, new_root);
        assert!(view.is_revoked(&swarm), "the old root is retired");
        assert_eq!(rec.revocations.parts[0].signer_key, new_root);
        assert!(rec.revocations.revoked().contains(&our_pk(&bad)), "every revoked key kept");
        assert!(rec.revocations.version() > before.revocations.version());
        // The owner's own credentials are issued again, by the new root.
        assert_eq!(ensure_own_credentials(owner.path(), Some(&own_c), Some(&own_p), t + 2), 1);
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().credential.unwrap().issuer_key, new_root);
        // The provider gets the hand-over and the new list.
        apply_fetched_lists(provider_dir.path(), &swarm, &rec.keychain.sets, &rec.revocations.parts).unwrap();
        let auth = SwarmAuthorizer::new(provider_dir.path().to_path_buf());
        let peer = member.libp2p_peer_id.to_string();
        assert!(auth.authorize(Some(&old), &peer, t + 3).is_err(), "the old root's credential is no longer trusted");
        let r = handle_enroll(owner.path(), sign_renew(old, "owner-node", t + 4, &member.keypair).unwrap(), "owner-node", &member.libp2p_peer_id.to_string(), t + 4);
        assert_eq!(r.status, EnrollStatus::Approved, "{}", r.message);
        assert_eq!(r.credentials[0].issuer_key, new_root);
        auth.authorize(Some(&r.credentials[0]), &peer, t + 5).unwrap();
        // Invites are signed by the new root now, with the hand-over that leads to it.
        let inv = create_invite(owner.path(), &swarm, &an_identity().libp2p_peer_id.to_string(), &[], HOUR * 1000, false, DEFAULT_MEMBER_CAPS, 0, 0, t + 6).unwrap();
        let inv = openhydra_network::swarm_enroll::Invite::from_magnet(&inv).unwrap();
        inv.verify(t + 7).unwrap();
        assert_eq!(inv.signer_key, new_root);
    }

    /// The batched secret move is kept in the owner's record on disk, not in memory: a CLI revoke
    /// burst, or the app closed within the minute, still moves the secret when an owner node next
    /// runs its swarm pass (it reads the record from the file).
    #[test]
    fn a_pending_secret_move_survives_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(dir.path(), "Acme", 1_000).unwrap().swarm_public_key;
        revoke_member(dir.path(), &swarm, &our_pk(&an_identity())).unwrap();
        revoke_member(dir.path(), &swarm, &our_pk(&an_identity())).unwrap();
        // What's on disk, read as a fresh process would.
        let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(swarm_file_path(dir.path(), &swarm).unwrap()).unwrap()).unwrap();
        let due = raw["rotate_due_at"].as_u64().unwrap();
        assert!(due > 0, "the pending move is in the file");
        let epoch = raw["secret_epoch"].as_u64().unwrap() as u32;
        // Hours later, the first pass of a restarted node moves it.
        assert!(rotate_if_due(dir.path(), &swarm, due + 3 * 3_600_000).unwrap());
        let r = read_swarm(dir.path(), &swarm).unwrap().unwrap();
        assert_eq!((r.secret_epoch, r.rotate_due_at), (epoch + 1, 0));
        assert!(!rotate_if_due(dir.path(), &swarm, due + 4 * 3_600_000).unwrap(), "once");
    }

    /// Fix plan B: a Provide credential carries the swarm's lowest credential schema, and its
    /// provider refuses older credentials with no key set at hand.
    #[test]
    fn a_provide_credential_carries_the_minimum_schema_its_provider_enforces() {
        let owner = tempfile::tempdir().unwrap();
        let provider_dir = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let t = now_unix_ms();
        change_keyset(owner.path(), &swarm, None, None, None, Some(3), t).unwrap();
        let (provider, member) = (an_identity(), an_identity());
        let req = build_enrollment_request(&provider, &swarm, "p", t).unwrap();
        let p = approve_member(owner.path(), &swarm, &req.magnet, "p", HOUR, t).unwrap();
        assert_eq!(p.credential.min_peer_schema, 3);
        // Pasted bare (no key sets with it): the provider has no key set at all.
        accept_credential(provider_dir.path(), &provider, &p.credential.to_magnet().unwrap(), "", t).unwrap();
        assert!(read_swarm(provider_dir.path(), &swarm).unwrap().unwrap().keychain.sets.is_empty(), "no key set here");
        let legacy = sign_credential_with_secret_hex(
            MembershipCredential::new_unsigned(our_pk(&member), "", "Acme", t, t + 3_600_000),
            read_swarm(owner.path(), &swarm).unwrap().unwrap().group_secret_key.as_deref().unwrap(),
        )
        .unwrap();
        let auth = SwarmAuthorizer::new(provider_dir.path().to_path_buf());
        let peer = member.libp2p_peer_id.to_string();
        assert!(matches!(auth.authorize(Some(&legacy), &peer, t + 1), Err(AuthzError::NotAuthorized(MembershipError::SchemaTooOld { .. }))));
        let req = build_enrollment_request(&member, &swarm, "m", t).unwrap();
        let v3 = approve_member(owner.path(), &swarm, &req.magnet, "m", HOUR, t).unwrap().credential;
        auth.authorize(Some(&v3), &peer, t + 1).unwrap();
    }

    // ── fix plan H, phase 5 (8 Dec 2026) ──

    /// An owner swarm, an owner node id, and a two-key device (consumer, provider) of a member that
    /// asked to join with an invite made by `invite(dir, swarm, node)`; returns the member's dir too.
    struct Joined {
        owner: tempfile::TempDir,
        member: tempfile::TempDir,
        swarm: String,
        node: String,
        c: Identity,
        p: Identity,
    }

    fn join_two_keys(auto: bool, caps: u32) -> Joined {
        use openhydra_network::swarm_enroll::EnrollStatus;
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let node = an_identity().libp2p_peer_id.to_string();
        let t = now_unix_ms();
        let inv = create_invite(owner.path(), &swarm, &node, &[], HOUR * 1000, auto, caps, 0, 0, t).unwrap();
        let member = tempfile::tempdir().unwrap();
        let (c, p) = (an_identity(), an_identity());
        request_join(member.path(), &inv, &c, Some(&p), None, "laptop", t).unwrap();
        let j = read_swarm(member.path(), &swarm).unwrap().unwrap().join.unwrap();
        let r = handle_enroll(owner.path(), join_wire(&j, &node, &c, t), &node, &c.libp2p_peer_id.to_string(), t);
        if !auto {
            assert_eq!(r.status, EnrollStatus::Pending, "{}", r.message);
        }
        Joined { owner, member, swarm, node, c, p }
    }

    fn owner_caps(w: &Joined, who: &Identity) -> Option<u32> {
        read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap().members.iter().find(|m| m.member_public_key == our_pk(who)).map(|m| m.caps)
    }

    /// Fix plan H (H7): a "use only" invite approved by hand grants no serving, whatever the owner
    /// picks; the member reads "approved to use, not to serve". A full invite still grants both; the
    /// owner's narrower choice still narrows; a request saved before the grant was copied in is
    /// capped by its invite, looked up.
    #[test]
    fn hand_approval_is_capped_by_what_the_invite_allowed() {
        use openhydra_network::swarm_enroll::EnrollStatus;
        let t = now_unix_ms();
        // Use only, by hand.
        let w = join_two_keys(false, CAP_SERVE);
        let rec = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap();
        assert!(rec.pending.iter().all(|p| p.invite_caps == Some(CAP_SERVE)), "the grant copied in at join");
        let pv = rec.to_view().pending;
        assert_eq!(pv.len(), 1);
        assert_eq!(pv[0].invite_allows.as_deref(), Some("consume"));
        assert_eq!(pv[0].grants, "consume", "what approving gives");
        assert_eq!(preview_pending_approval(w.owner.path(), &w.swarm, &our_pk(&w.c), None, t).unwrap().grants, CAP_SERVE);
        // The owner asks for use and serve: still use only.
        approve_pending(w.owner.path(), &w.swarm, &our_pk(&w.c), Some(DEFAULT_MEMBER_CAPS), 3600, t).unwrap();
        assert_eq!(owner_caps(&w, &w.c), Some(CAP_SERVE));
        assert_eq!(owner_caps(&w, &w.p), None, "the provider key is declined");
        assert!(read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap().members.iter().all(|m| m.caps & CAP_PROVIDE == 0), "nothing serves");
        // The member collects and reads it as the auto-approve path's result reads.
        let j = read_swarm(w.member.path(), &w.swarm).unwrap().unwrap().join.unwrap();
        let r = handle_enroll(w.owner.path(), join_wire(&j, &w.node, &w.c, t), &w.node, &w.c.libp2p_peer_id.to_string(), t);
        assert_eq!(r.status, EnrollStatus::Approved, "{}", r.message);
        note_declined(w.member.path(), &w.swarm, &r.results);
        store_online_credentials(w.member.path(), &w.swarm, &r.credentials, r.keychain.as_ref(), &[&w.c, &w.p], "", t).unwrap();
        assert_eq!(read_swarm(w.member.path(), &w.swarm).unwrap().unwrap().to_view().grant_note.as_deref(), Some("approved to use, not to serve"));

        // Naming the provider key: the device's consumer key is approved all the same.
        let w = join_two_keys(false, CAP_SERVE);
        approve_pending(w.owner.path(), &w.swarm, &our_pk(&w.p), None, 3600, t).unwrap();
        assert_eq!((owner_caps(&w, &w.c), owner_caps(&w, &w.p)), (Some(CAP_SERVE), None));

        // A full invite: both.
        let w = join_two_keys(false, DEFAULT_MEMBER_CAPS);
        assert_eq!(read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap().to_view().pending[0].grants, "member");
        approve_pending(w.owner.path(), &w.swarm, &our_pk(&w.c), None, 3600, t).unwrap();
        assert_eq!((owner_caps(&w, &w.c), owner_caps(&w, &w.p)), (Some(CAP_SERVE), Some(CAP_PROVIDE)));
        // The owner's narrower choice: use only.
        let w = join_two_keys(false, DEFAULT_MEMBER_CAPS);
        approve_pending(w.owner.path(), &w.swarm, &our_pk(&w.c), Some(CAP_SERVE), 3600, t).unwrap();
        assert_eq!((owner_caps(&w, &w.c), owner_caps(&w, &w.p)), (Some(CAP_SERVE), None));

        // A request saved before the field existed: capped by its invite, looked up by code hash.
        let w = join_two_keys(false, CAP_SERVE);
        let mut rec = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap();
        for p in rec.pending.iter_mut() {
            let mut v = serde_json::to_value(&*p).unwrap();
            v.as_object_mut().unwrap().remove("invite_caps");
            *p = serde_json::from_value(v).unwrap();
            assert_eq!(p.invite_caps, None);
        }
        write_swarm(w.owner.path(), &rec).unwrap();
        approve_pending(w.owner.path(), &w.swarm, &our_pk(&w.c), None, 3600, t).unwrap();
        assert_eq!((owner_caps(&w, &w.c), owner_caps(&w, &w.p)), (Some(CAP_SERVE), None), "an old request gains nothing");
        // One from before invites were kept (no invite, no grant): what its role asks, as before.
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let old = an_identity();
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        rec.pending.push(PendingRequest { request: build_enrollment_request(&old, &swarm, "old", t).unwrap().request, role: "both".into(), received_at: t, code: String::new(), from_peer: old.libp2p_peer_id.to_string(), device: String::new(), invite: String::new(), invite_caps: None });
        write_swarm(owner.path(), &rec).unwrap();
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view().pending[0].invite_allows, None);
        approve_pending(owner.path(), &swarm, &our_pk(&old), None, 3600, t).unwrap();
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().members[0].caps, DEFAULT_MEMBER_CAPS);
    }

    /// Fix plan H (H6): the device code the joiner sees for itself (from its own keys, at once from
    /// the join) is the one the owner sees on the waiting row and then on the member row; a member
    /// without a device statement keeps its key's fingerprint.
    #[test]
    fn both_sides_see_the_same_device_code() {
        use openhydra_network::swarm_enroll::device_code;
        let t = now_unix_ms();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let node = an_identity().libp2p_peer_id.to_string();
        let inv = create_invite(owner.path(), &swarm, &node, &[], HOUR * 1000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap();
        let member = tempfile::tempdir().unwrap();
        let (c, p, k) = (an_identity(), an_identity(), an_identity());
        let joined = request_join(member.path(), &inv, &c, Some(&p), Some(&k), "laptop", t).unwrap();
        let mine = device_code(&[our_pk(&k), our_pk(&c), our_pk(&p)]);
        assert_eq!(joined.device_code.as_deref(), Some(mine.as_str()), "the join's own view has it");
        let j = read_swarm(member.path(), &swarm).unwrap().unwrap().join.unwrap();
        handle_enroll(owner.path(), join_wire(&j, &node, &c, t), &node, &c.libp2p_peer_id.to_string(), t);
        let pending = read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view().pending;
        assert_eq!(pending[0].device_code, mine, "the owner's waiting row");
        assert_eq!(preview_pending_approval(owner.path(), &swarm, &our_pk(&p), None, t).unwrap().device_code, mine);
        approve_pending(owner.path(), &swarm, &our_pk(&c), None, 3600, t).unwrap();
        let members = read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view().members;
        assert_eq!(members.len(), 1);
        assert_eq!(members[0].device_code, mine, "the member row");
        assert_eq!(members[0].grant, "member");
        // Pasted request: its key's fingerprint, as before.
        let m = an_identity();
        approve_member(owner.path(), &swarm, &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap();
        let v = read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view();
        let row = v.members.iter().find(|r| r.member_public_key == our_pk(&m)).unwrap();
        assert_eq!(row.device_code, key_fingerprint(&our_pk(&m)));
    }

    /// Fix plan H (H18): limits given at approval go on the device's key that uses the swarm (teams
    /// and models only: other claims kept), show on its row, and a change keeps the list not sent.
    #[test]
    fn limits_at_approval_and_later() {
        let t = now_unix_ms();
        let w = join_two_keys(false, DEFAULT_MEMBER_CAPS);
        let lim = MemberLimits::cleaned(Some(&[" research ".into(), "".into(), "research".into()]), Some(&["qwen3:8b".into()])).unwrap();
        assert_eq!(lim.teams.as_deref(), Some(&["research".to_string()][..]), "trimmed, blanks dropped, once");
        assert!(MemberLimits::cleaned(Some(&["a\nb".into()]), None).is_err());
        assert!(MemberLimits::cleaned(None, Some(&vec!["m".to_string(); 1]).map(|v| v.as_slice())).is_ok());
        let many: Vec<String> = (0..=openhydra_network::membership::MAX_CLAIM_ITEMS).map(|i| format!("t{i}")).collect();
        assert!(MemberLimits::cleaned(Some(&many), None).is_err());
        let cred = approve_pending_with(w.owner.path(), &w.swarm, &our_pk(&w.c), None, Some(&lim), 3600, t).unwrap();
        assert_eq!((cred.teams.clone(), cred.models.clone()), (vec!["research".to_string()], vec!["qwen3:8b".to_string()]));
        verify_credential(&cred, t + 1, &BTreeSet::new()).unwrap();
        let rec = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap();
        let of = |who: &Identity| rec.members.iter().find(|m| m.member_public_key == our_pk(who)).unwrap().claims.clone();
        assert_eq!(of(&w.c).models, vec!["qwen3:8b".to_string()]);
        assert!(of(&w.p).is_empty(), "the serving key isn't limited");
        let row = &rec.to_view().members[0];
        assert_eq!((row.teams.clone(), row.models.clone()), (vec!["research".to_string()], vec!["qwen3:8b".to_string()]));
        // Teams changed only: models kept; other claims kept.
        let mut r = rec.clone();
        r.members.iter_mut().find(|m| m.member_public_key == our_pk(&w.c)).unwrap().claims.quota_class = "gold".into();
        write_swarm(w.owner.path(), &r).unwrap();
        set_member_limits(w.owner.path(), &w.swarm, &our_pk(&w.p), &MemberLimits::cleaned(Some(&["ops".into()]), None).unwrap()).unwrap();
        let rec = read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap();
        let c = rec.members.iter().find(|m| m.member_public_key == our_pk(&w.c)).unwrap().claims.clone();
        assert_eq!((c.teams, c.models, c.quota_class), (vec!["ops".to_string()], vec!["qwen3:8b".to_string()], "gold".to_string()));
        // An empty list clears it.
        set_member_limits(w.owner.path(), &w.swarm, &our_pk(&w.c), &MemberLimits::cleaned(None, Some(&[])).unwrap()).unwrap();
        assert!(read_swarm(w.owner.path(), &w.swarm).unwrap().unwrap().members.iter().all(|m| m.claims.models.is_empty()));
        // Pasted request, approved with limits.
        let m = an_identity();
        let a = approve_member_with_limits(w.owner.path(), &w.swarm, &build_enrollment_request(&m, &w.swarm, "m", t).unwrap().magnet, "m", 3600, CAP_SERVE, Some(&lim), t).unwrap();
        assert_eq!(a.credential.models, vec!["qwen3:8b".to_string()]);
    }

    /// Fix plan H (H17): automatic renewal off: a member's renewal is refused with the neutral reason;
    /// the owner sees when it asked (saved once) and renews it by hand, once; guests stay guests.
    #[test]
    fn auto_renew_off_refuses_and_the_owner_renews_by_hand() {
        use openhydra_network::swarm_enroll::{sign_renew, EnrollStatus};
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let me = "owner-node";
        let t = now_unix_ms();
        let m = an_identity();
        let cred = approve_member(owner.path(), &swarm, &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap().credential;
        let renew = |at: u64| handle_enroll(owner.path(), sign_renew(cred.clone(), me, at, &m.keypair).unwrap(), me, &m.libp2p_peer_id.to_string(), at);
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view().auto_renew, Some(true), "on by default");
        assert_eq!(renew(t + 1).status, EnrollStatus::Approved);
        set_auto_renew(owner.path(), &swarm, false).unwrap();
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view().auto_renew, Some(false));
        let r = renew(t + 2);
        assert_eq!((r.status, r.message.as_str()), (EnrollStatus::Refused, AUTO_RENEW_OFF));
        let asked = || read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view().members[0].renew_asked_at;
        assert_eq!(asked(), Some(t + 2));
        renew(t + 3);
        assert_eq!(asked(), Some(t + 2), "the first ask kept, not rewritten");
        allow_renewal(owner.path(), &swarm, &our_pk(&m)).unwrap();
        assert!(read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view().members[0].renew_allowed);
        assert_eq!(renew(t + 4).status, EnrollStatus::Approved, "renewed by hand");
        assert_eq!(asked(), None);
        assert_eq!(renew(t + 5).message, AUTO_RENEW_OFF, "once");
        // A stranger still gets the one refusal.
        let x = an_identity();
        let other = create_swarm(owner.path(), "B", t).unwrap().swarm_public_key;
        let xc = approve_member(owner.path(), &other, &build_enrollment_request(&x, &other, "x", t).unwrap().magnet, "x", 3600, t).unwrap().credential;
        let mut forged = xc.clone();
        forged.swarm_public_key = swarm.clone();
        let r = handle_enroll(owner.path(), sign_renew(forged, me, t, &x.keypair).unwrap(), me, &x.libp2p_peer_id.to_string(), t);
        assert_eq!(r.message, "not approved");
        // On again: renews; a guest stays refused as a guest.
        set_auto_renew(owner.path(), &swarm, true).unwrap();
        assert_eq!(renew(t + 6).status, EnrollStatus::Approved);
        set_member_renewable(owner.path(), &swarm, &our_pk(&m), false).unwrap();
        assert!(renew(t + 7).message.contains("isn't renewed"));
        // A member can't change it.
        assert!(set_auto_renew(tempfile::tempdir().unwrap().path(), &swarm, false).is_err());
    }

    /// Fix plan I (I5): a restored owner tells a member approved after its backup, and only such a
    /// member (credential the swarm's, not revoked), to ask for a new invite; one revoked after the
    /// backup, a stranger, and a member of an owner never restored get the one refusal.
    #[test]
    fn a_member_who_joined_after_the_backup_is_told_so() {
        use openhydra_network::swarm_enroll::{sign_renew, EnrollStatus};
        let pass = "copper lantern orbit meadow";
        let old = tempfile::tempdir().unwrap();
        let swarm = create_swarm(old.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let t = now_unix_ms();
        let me = "owner-node";
        let approve = |who: &Identity| approve_member(old.path(), &swarm, &build_enrollment_request(who, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap().credential;
        let (a, b, x) = (an_identity(), an_identity(), an_identity());
        let ca = approve(&a);
        let backup = export_backup(old.path(), &swarm, pass, t).unwrap();
        let cb = approve(&b);
        let cx = approve(&x);
        revoke_member(old.path(), &swarm, &our_pk(&x)).unwrap();
        let net = read_swarm(old.path(), &swarm).unwrap().unwrap();
        // Not restored: a member with no record gets the one refusal.
        let mut lost = net.clone();
        lost.members.retain(|m| m.member_public_key != our_pk(&b));
        write_swarm(old.path(), &lost).unwrap();
        let renew_at = |dir: &Path, c: &MembershipCredential, who: &Identity| handle_enroll(dir, sign_renew(c.clone(), me, t + 10, &who.keypair).unwrap(), me, &who.libp2p_peer_id.to_string(), t + 10);
        assert_eq!(renew_at(old.path(), &cb, &b).message, "not approved", "never restored");

        let new = tempfile::tempdir().unwrap();
        import_backup(new.path(), &backup, pass, false).unwrap();
        let f = RestoreFindings { bootstraps: 2, members: 0, lists: net.revocations.parts.clone(), keysets: net.keychain.sets.clone(), epoch: net.secret_epoch, catalogue: net.catalogue.clone() };
        assert!(finish_restore(new.path(), &swarm, &f, t + 5).unwrap());
        let r = renew_at(new.path(), &cb, &b);
        assert_eq!((r.status, r.message.as_str()), (EnrollStatus::Refused, JOINED_AFTER_BACKUP));
        assert_eq!(renew_at(new.path(), &ca, &a).status, EnrollStatus::Approved, "a member from before the backup renews");
        assert_eq!(renew_at(new.path(), &cx, &x).message, "not approved", "revoked after the backup");
        // A stranger: another swarm's credential relabelled as this one's.
        let s = an_identity();
        let other = create_swarm(old.path(), "B", t).unwrap().swarm_public_key;
        let mut cs = approve_member(old.path(), &other, &build_enrollment_request(&s, &other, "s", t).unwrap().magnet, "s", 3600, t).unwrap().credential;
        cs.swarm_public_key = swarm.clone();
        assert_eq!(renew_at(new.path(), &cs, &s).message, "not approved");
        // Someone else presenting b's credential can't prove its key.
        assert!(sign_renew(cb.clone(), me, t, &s.keypair).is_err());
        // The member's view.
        let mdir = tempfile::tempdir().unwrap();
        accept_credential(mdir.path(), &b, &approve_member(old.path(), &swarm, &build_enrollment_request(&b, &swarm, "b", t).unwrap().magnet, "b", 3600, t).unwrap().magnet, "", t).unwrap();
        note_renew_refused(mdir.path(), &swarm, t, JOINED_AFTER_BACKUP);
        assert!(read_swarm(mdir.path(), &swarm).unwrap().unwrap().to_view().joined_after_backup);
        note_renew_refused(mdir.path(), &swarm, t, "not approved");
        assert!(!read_swarm(mdir.path(), &swarm).unwrap().unwrap().to_view().joined_after_backup);
    }

    /// Fix plan H (H10/H14): a member's status: since when renewals fail (the first refusal), the
    /// owner unreachable (saved when it starts and ends, not at each try), steps behind the secret,
    /// lookups failing; none of it on an owner's view.
    #[test]
    fn a_members_status_shows_every_state() {
        let t = now_unix_ms();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let m = an_identity();
        let mdir = tempfile::tempdir().unwrap();
        accept_credential(mdir.path(), &m, &approve_member(owner.path(), &swarm, &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap().magnet, "", t).unwrap();
        let view = || read_swarm(mdir.path(), &swarm).unwrap().unwrap().to_view();
        let v = view();
        assert_eq!((v.renew_failing_since, v.owner_unreachable_since, v.secret_behind, v.lookup_failing_since, v.auto_renew), (None, None, None, None, None));
        // Owner unreachable: written once when it starts, once when it ends.
        assert!(note_owner_reachable(mdir.path(), &swarm, false, t + 1));
        assert!(!note_owner_reachable(mdir.path(), &swarm, false, t + 2), "no write at the next failed try");
        assert_eq!(view().owner_unreachable_since, Some(t + 1));
        assert!(note_owner_reachable(mdir.path(), &swarm, true, t + 3));
        assert!(!note_owner_reachable(mdir.path(), &swarm, true, t + 4));
        assert_eq!(view().owner_unreachable_since, None);
        assert!(!note_owner_reachable(owner.path(), &swarm, false, t), "never on the owner's record");
        // Renewals refused: since the first.
        note_renew_refused(mdir.path(), &swarm, t + 10, "busy elsewhere");
        note_renew_refused(mdir.path(), &swarm, t + 20, "busy elsewhere");
        let v = view();
        assert_eq!((v.renew_failing_since, v.renew_declined.as_deref()), (Some(t + 10), Some("busy elsewhere")));
        // Behind on the secret, 1 to 16; further is "stranded".
        let mut rec = read_swarm(mdir.path(), &swarm).unwrap().unwrap();
        rec.rekey_to = rec.secret_epoch + 3;
        rec.nothing_since = t + 30;
        write_swarm(mdir.path(), &rec).unwrap();
        let v = view();
        assert_eq!((v.secret_behind, v.lookup_failing_since, v.stranded), (Some(3), Some(t + 30), false));
        rec.rekey_to = rec.secret_epoch + MAX_PREV_SECRETS as u32 + 1;
        write_swarm(mdir.path(), &rec).unwrap();
        let v = view();
        assert_eq!((v.secret_behind, v.stranded), (None, true));
        // A renewal that lands clears the failing states.
        let mut rec = read_swarm(mdir.path(), &swarm).unwrap().unwrap();
        rec.rekey_to = 0;
        rec.owner_unreachable_since = t;
        write_swarm(mdir.path(), &rec).unwrap();
        let fresh = approve_member(owner.path(), &swarm, &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, "m", 3600, t + 40).unwrap().credential;
        store_online_credentials(mdir.path(), &swarm, &[fresh], None, &[&m], "", t + 40).unwrap();
        let v = view();
        assert_eq!((v.renew_failing_since, v.renew_declined, v.owner_unreachable_since), (None, None, None));
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view().renew_failing_since, None);
    }

    /// Fix plan H (H2): a group's `advertised` comes from the provider's status, only adverts still
    /// counting (10 minutes), and empty without a provider.
    #[test]
    fn advertised_models_come_from_the_providers_status() {
        let owner = tempfile::tempdir().unwrap();
        let a = create_swarm(owner.path(), "A", 1_000).unwrap();
        let b = create_swarm(owner.path(), "B", 1_000).unwrap();
        let now = 10_000_000;
        let status = serde_json::json!({"advertised": {
            a.swarm_public_key.clone(): {"models": ["qwen3:8b", "llama3"], "at_ms": now - 60_000},
            b.swarm_public_key.clone(): {"models": ["old"], "at_ms": now - openhydra_network::swarm_blob::ADVERT_MAX_AGE_MS},
        }});
        let mut views = vec![a.clone(), b.clone()];
        apply_advertised(&mut views, Some(&status), now);
        assert_eq!(views[0].advertised, vec!["qwen3:8b".to_string(), "llama3".to_string()]);
        assert!(views[1].advertised.is_empty(), "an advert 10 minutes old no longer counts");
        apply_advertised(&mut views, None, now);
        assert!(views.iter().all(|v| v.advertised.is_empty()), "no provider running");
    }

    /// Fix plan H (H8): the invite carries the owner's choice, signed; the preview reads it.
    #[test]
    fn an_invite_says_whether_it_approves_by_itself() {
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let node = an_identity().libp2p_peer_id.to_string();
        let t = now_unix_ms();
        for auto in [false, true] {
            let inv = create_invite(owner.path(), &swarm, &node, &[], HOUR * 1000, auto, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap();
            let i = preview_invite(&inv, t).unwrap();
            assert_eq!(i.auto_approve, auto);
            assert!(!i.code.is_empty(), "every invite has a code: the code says nothing");
        }
    }

    /// Fix plan H (H3, Sam 8 Dec 2026): a member added by one bundled request code is one device:
    /// one row, the device code the joiner reads out, each key granted at most its role (a "use" key
    /// never serves, whatever the owner grants), one pass code back, and revoking one key revokes
    /// the device. Without the group named, the keys stay separate rows; a bare code still works.
    #[test]
    fn a_bundled_request_code_is_one_device() {
        use openhydra_network::swarm_enroll::{device_code, PassBundle};
        let t = now_unix_ms();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let keys = tempfile::tempdir().unwrap();
        let path = |n: &str| keys.path().join(format!("{n}.key"));
        let (code_str, code) = request_bundle_at(&[("consume", &path("c")), ("provide", &path("p")), ("control", &path("k"))], &swarm, "laptop", t).unwrap();
        let id = |n: &str| Identity::load_or_create(&path(n)).unwrap();
        let (c, p, k) = (id("c"), id("p"), id("k"));
        assert_eq!(code, device_code(&[our_pk(&c), our_pk(&p), our_pk(&k)]), "the joiner's code, from its own keys");
        let pv = preview_request_code(&code_str).unwrap();
        assert!(pv.bundled && pv.one_device);
        assert_eq!(pv.roles, vec!["consume", "provide", "control"]);
        assert_eq!(pv.code, code, "the owner checks the same code before approving");
        // Everything asked for, use and serve granted: control isn't (not in the grant).
        let a = approve_request_bundle(owner.path(), &swarm, &code_str, "laptop", 3600, DEFAULT_MEMBER_CAPS, None, t).unwrap();
        assert_eq!(a.passes.iter().map(|(r, _)| r.as_str()).collect::<Vec<_>>(), vec!["consume", "provide"]);
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        let caps = |who: &Identity| rec.members.iter().find(|m| m.member_public_key == our_pk(who)).map(|m| m.caps);
        assert_eq!((caps(&c), caps(&p), caps(&k)), (Some(CAP_SERVE), Some(CAP_PROVIDE), None));
        let v = rec.to_view();
        assert_eq!(v.members.len(), 1, "one row");
        assert_eq!(v.members[0].device_code, code, "the owner's row shows the same code");
        assert_eq!(v.members[0].grant, "member");
        // The member pastes one code and holds both passes, each bound to its own key.
        let mdir = tempfile::tempdir().unwrap();
        assert!(PassBundle::is_bundle(&a.bundle));
        let pick = |kind: &str| match kind {
            "provider" => path("p"),
            "control" => path("k"),
            _ => path("c"),
        };
        let mv = accept_pass_bundle(mdir.path(), &a.bundle, pick, "", t).unwrap();
        assert!(mv.member_can_provide);
        let mrec = read_swarm(mdir.path(), &swarm).unwrap().unwrap();
        assert_eq!(mrec.credential.as_ref().unwrap().member_public_key, our_pk(&c));
        assert_eq!(mrec.provide_credential.as_ref().unwrap().member_public_key, our_pk(&p));
        // A pass bundle accepted with the keys swapped: refused (each pass binds its own key).
        assert!(accept_pass_bundle(tempfile::tempdir().unwrap().path(), &a.bundle, |_| path("c"), "", t).is_err());
        // Revoking one key revokes the device.
        revoke_member(owner.path(), &swarm, &our_pk(&p)).unwrap();
        let rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        for who in [&c, &p, &k] {
            assert!(rec.revoked.contains(&our_pk(who)), "every key of the device");
        }

        // Role caps: a "use" key gets at most use whatever the grant; with every capability asked.
        let k2 = tempfile::tempdir().unwrap();
        let (only_use, _) = request_bundle_at(&[("consume", &k2.path().join("c.key"))], &swarm, "phone", t).unwrap();
        let a = approve_request_bundle(owner.path(), &swarm, &only_use, "phone", 3600, CAP_SERVE | CAP_PROVIDE | CAP_CONTROL, None, t).unwrap();
        assert_eq!(a.passes[0].1.credential.effective_capabilities(), CAP_SERVE, "a use key never serves");
        // A grant none of its keys can hold: refused, nothing written.
        let k3 = tempfile::tempdir().unwrap();
        let (serve_only, _) = request_bundle_at(&[("provide", &k3.path().join("p.key"))], &swarm, "rig", t).unwrap();
        assert!(approve_request_bundle(owner.path(), &swarm, &serve_only, "rig", 3600, CAP_SERVE, None, t).is_err());
        // For another group: refused.
        let other = create_swarm(owner.path(), "B", t).unwrap().swarm_public_key;
        let k4 = tempfile::tempdir().unwrap();
        let (for_b, _) = request_bundle_at(&[("consume", &k4.path().join("c.key"))], &other, "x", t).unwrap();
        assert!(approve_request_bundle(owner.path(), &swarm, &for_b, "x", 3600, CAP_SERVE, None, t).is_err());

        // No group named: two keys, two rows (nothing binds them), each its own fingerprint.
        let k5 = tempfile::tempdir().unwrap();
        let (unpinned, ucode) = request_bundle_at(&[("consume", &k5.path().join("c.key")), ("provide", &k5.path().join("p.key"))], "", "tablet", t).unwrap();
        let upv = preview_request_code(&unpinned).unwrap();
        assert!(!upv.one_device);
        assert_eq!(upv.code, ucode, "without the group key both sides still read the same code, over every key");
        let before = read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view().members.len();
        approve_request_bundle(owner.path(), &swarm, &unpinned, "tablet", 3600, DEFAULT_MEMBER_CAPS, None, t).unwrap();
        assert_eq!(read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view().members.len(), before + 2);
        // A bare code still works, and previews as one key with no stated role.
        let m = an_identity();
        let bare = build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet;
        let pv = preview_request_code(&bare).unwrap();
        assert!(!pv.bundled && pv.roles == vec![String::new()] && pv.code == key_fingerprint(&our_pk(&m)));
        approve_member_with_caps(owner.path(), &swarm, &bare, "m", 3600, CAP_SERVE, t).unwrap();
    }

    /// Fix plan H (H3): a pass bundle previews as what accepting it then stores (group, name, each
    /// pass's key, grant and expiry); a tampered inner pass and passes for different groups are
    /// refused before anything is added.
    #[test]
    fn a_pass_bundle_previews_as_it_is_then_stored() {
        use openhydra_network::swarm_enroll::{PassBundle, RolePass, BUNDLE_VERSION};
        let t = now_unix_ms();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let keys = tempfile::tempdir().unwrap();
        let path = |n: &str| keys.path().join(format!("{n}.key"));
        let (code, _) = request_bundle_at(&[("consume", &path("c")), ("provide", &path("p"))], &swarm, "laptop", t).unwrap();
        let a = approve_request_bundle(owner.path(), &swarm, &code, "laptop", 3600, DEFAULT_MEMBER_CAPS, None, t).unwrap();
        let pv = preview_pass_bundle(&a.bundle, t).unwrap();
        assert_eq!((pv.swarm_public_key.as_str(), pv.swarm_label.as_str(), pv.grant.as_str(), pv.control), (swarm.as_str(), "Acme", "member", false));
        assert_eq!(pv.roles, vec!["consume", "provide"]);
        assert_eq!(pv.fingerprint, key_fingerprint(&swarm));
        let mdir = tempfile::tempdir().unwrap();
        accept_pass_bundle(mdir.path(), &a.bundle, |k| if k == "provider" { path("p") } else { path("c") }, "", t).unwrap();
        let rec = read_swarm(mdir.path(), &swarm).unwrap().unwrap();
        let (c, p) = (rec.credential.unwrap(), rec.provide_credential.unwrap());
        assert_eq!((pv.passes[0].member_public_key.clone(), pv.passes[0].capabilities, pv.passes[0].expires_at), (c.member_public_key.clone(), c.effective_capabilities(), c.expires_at));
        assert_eq!((pv.passes[1].member_public_key.clone(), pv.passes[1].capabilities, pv.passes[1].expires_at), (p.member_public_key.clone(), p.effective_capabilities(), p.expires_at));
        assert_eq!(pv.expires_at, c.expires_at.min(p.expires_at));
        // A tampered inner pass: refused.
        let mut b = PassBundle::from_magnet(&a.bundle).unwrap();
        b.passes[1].credential.expires_at += 1;
        assert!(preview_pass_bundle(&b.to_magnet().unwrap(), t).unwrap_err().contains("the provide pass"));
        // Passes for different groups: refused.
        let other = create_swarm(owner.path(), "B", t).unwrap().swarm_public_key;
        let k2 = tempfile::tempdir().unwrap();
        let (ocode, _) = request_bundle_at(&[("provide", &k2.path().join("p.key"))], &other, "x", t).unwrap();
        let ob = PassBundle::from_magnet(&approve_request_bundle(owner.path(), &other, &ocode, "x", 3600, DEFAULT_MEMBER_CAPS, None, t).unwrap().bundle).unwrap();
        let mixed = PassBundle { version: BUNDLE_VERSION, passes: vec![b.passes[0].clone(), RolePass { role: "provide".into(), credential: ob.passes[0].credential.clone() }], keysets: Vec::new() };
        assert!(preview_pass_bundle(&mixed.to_magnet_unchecked().unwrap(), t).is_err());
        // A bare pass still previews as before.
        let bare = PassBundle::from_magnet(&a.bundle).unwrap().single_codes().unwrap().remove(0).1;
        assert_eq!(preview_credential(&bare, t).unwrap(), c);
    }


    // ── review fixes, 8 Dec 2026 ──

    /// Review #2: limits the owner set on a pre-v2 member (no grant kept) survive its first renewal,
    /// on the pass and on the record; one never limited still takes its claims from that renewal.
    #[test]
    fn a_legacy_members_limits_survive_its_first_renewal() {
        use openhydra_network::swarm_enroll::{sign_renew, EnrollStatus};
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let me = "owner-node";
        let t = now_unix_ms();
        let m = an_identity();
        let cred = approve_member(owner.path(), &swarm, &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap().credential;
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        rec.members[0].caps = 0; // as a pre-v2 record
        write_swarm(owner.path(), &rec).unwrap();
        set_member_limits(owner.path(), &swarm, &our_pk(&m), &MemberLimits::cleaned(Some(&["ops".into()]), Some(&["qwen3:8b".into()])).unwrap()).unwrap();
        let r = handle_enroll(owner.path(), sign_renew(cred, me, t + 1, &m.keypair).unwrap(), me, &m.libp2p_peer_id.to_string(), t + 1);
        assert_eq!(r.status, EnrollStatus::Approved, "{}", r.message);
        assert_eq!((r.credentials[0].teams.clone(), r.credentials[0].models.clone()), (vec!["ops".to_string()], vec!["qwen3:8b".to_string()]), "on the pass");
        let c = read_swarm(owner.path(), &swarm).unwrap().unwrap().members[0].claims.clone();
        assert_eq!((c.teams, c.models), (vec!["ops".to_string()], vec!["qwen3:8b".to_string()]), "on the record");
    }

    /// Review #4: switching automatic renewal either way spends nothing left from before: a hand
    /// renewal and an ask are cleared.
    #[test]
    fn switching_auto_renew_clears_hand_renewals() {
        use openhydra_network::swarm_enroll::sign_renew;
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let me = "owner-node";
        let t = now_unix_ms();
        let m = an_identity();
        let cred = approve_member(owner.path(), &swarm, &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap().credential;
        set_auto_renew(owner.path(), &swarm, false).unwrap();
        handle_enroll(owner.path(), sign_renew(cred.clone(), me, t, &m.keypair).unwrap(), me, &m.libp2p_peer_id.to_string(), t);
        let row = || read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view().members[0].clone();
        allow_renewal(owner.path(), &swarm, &our_pk(&m)).unwrap();
        assert!(row().renew_allowed && row().renew_asked_at.is_some(), "set before the switch");
        // Switched on: cleared at once.
        set_auto_renew(owner.path(), &swarm, true).unwrap();
        assert_eq!((row().renew_allowed, row().renew_asked_at), (false, None), "after switching on");
        // Switched off again with a fresh ask and hand renewal: cleared again.
        set_auto_renew(owner.path(), &swarm, false).unwrap();
        handle_enroll(owner.path(), sign_renew(cred.clone(), me, t, &m.keypair).unwrap(), me, &m.libp2p_peer_id.to_string(), t);
        allow_renewal(owner.path(), &swarm, &our_pk(&m)).unwrap();
        set_auto_renew(owner.path(), &swarm, true).unwrap();
        set_auto_renew(owner.path(), &swarm, false).unwrap();
        assert_eq!((row().renew_allowed, row().renew_asked_at), (false, None), "after switching off");
        let r = handle_enroll(owner.path(), sign_renew(cred, me, t + 1, &m.keypair).unwrap(), me, &m.libp2p_peer_id.to_string(), t + 1);
        assert_eq!(r.message, AUTO_RENEW_OFF, "the old hand renewal isn't spent");
        assert!(AUTO_RENEW_OFF.ends_with("ask the owner to renew this device"));
    }

    /// Review #6: a bundled code is refused, as an online join is, when a key of its device was
    /// removed or the device turned down this week; and when it is older than a week.
    #[test]
    fn a_bundle_is_checked_as_a_join_is() {
        let t = now_unix_ms();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let keys = tempfile::tempdir().unwrap();
        let p = |n: &str| keys.path().join(format!("{n}.key"));
        let id = |n: &str| Identity::load_or_create(&p(n)).unwrap();
        // The control key (never granted here) was revoked: the whole device is refused.
        let (code, _) = request_bundle_at(&[("consume", &p("c")), ("control", &p("k"))], &swarm, "laptop", t).unwrap();
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        rec.revoked.insert(our_pk(&id("k")));
        write_swarm(owner.path(), &rec).unwrap();
        assert!(approve_request_bundle(owner.path(), &swarm, &code, "laptop", 3600, CAP_SERVE, None, t).unwrap_err().contains("removed from the group"));
        // Turned down this week.
        let (code, _) = request_bundle_at(&[("consume", &p("c2")), ("provide", &p("p2"))], &swarm, "desk", t).unwrap();
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        rec.denied.push((our_pk(&id("p2")), t - 1000));
        write_swarm(owner.path(), &rec).unwrap();
        assert!(approve_request_bundle(owner.path(), &swarm, &code, "desk", 3600, DEFAULT_MEMBER_CAPS, None, t).unwrap_err().contains("turned this device down"));
        // A week old: refused; just under: taken.
        let (old, _) = request_bundle_at(&[("consume", &p("c3"))], &swarm, "old", t - REQUEST_CODE_MAX_AGE_MS - 1).unwrap();
        assert_eq!(approve_request_bundle(owner.path(), &swarm, &old, "old", 3600, CAP_SERVE, None, t).unwrap_err(), "this request code is too old; ask them to make a new one");
        let (old_ok, _) = request_bundle_at(&[("consume", &p("c4"))], "", "old", t - REQUEST_CODE_MAX_AGE_MS + 60_000).unwrap();
        approve_request_bundle(owner.path(), &swarm, &old_ok, "old", 3600, CAP_SERVE, None, t).unwrap();
        let (old_unbound, _) = request_bundle_at(&[("consume", &p("c5"))], "", "old", t - REQUEST_CODE_MAX_AGE_MS - 1).unwrap();
        assert!(approve_request_bundle(owner.path(), &swarm, &old_unbound, "old", 3600, CAP_SERVE, None, t).is_err(), "unbound: by its requests' time");
    }

    /// Review #7: a restoring owner says "restoring" only to a member whose credential is the
    /// swarm's (renewal) or who holds a live invite (join); a stranger gets the one refusal.
    #[test]
    fn a_restoring_owner_says_so_only_to_its_own() {
        use openhydra_network::swarm_enroll::{sign_renew, EnrollStatus, Invite};
        let pass = "copper lantern orbit meadow";
        let old = tempfile::tempdir().unwrap();
        let swarm = create_swarm(old.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let t = now_unix_ms();
        let me = "owner-node";
        let a = an_identity();
        let ca = approve_member(old.path(), &swarm, &build_enrollment_request(&a, &swarm, "a", t).unwrap().magnet, "a", 3600, t).unwrap().credential;
        let backup = export_backup(old.path(), &swarm, pass, t).unwrap();
        let new = tempfile::tempdir().unwrap();
        import_backup(new.path(), &backup, pass, false).unwrap();
        let renew = |c: &MembershipCredential, who: &Identity| handle_enroll(new.path(), sign_renew(c.clone(), me, t, &who.keypair).unwrap(), me, &who.libp2p_peer_id.to_string(), t);
        assert_eq!(renew(&ca, &a).status, EnrollStatus::Busy, "its own member is told to wait");
        // A stranger's made-up credential naming the group, proven by its own key.
        let s = an_identity();
        let other = create_swarm(old.path(), "B", t).unwrap().swarm_public_key;
        let mut cs = approve_member(old.path(), &other, &build_enrollment_request(&s, &other, "s", t).unwrap().magnet, "s", 3600, t).unwrap().credential;
        cs.swarm_public_key = swarm.clone();
        let r = renew(&cs, &s);
        assert_eq!((r.status, r.message.as_str()), (EnrollStatus::Refused, "not approved"));
        // A join with an invite the restoring record holds: "restoring"; with none: the one refusal.
        let mut rec = read_swarm(new.path(), &swarm).unwrap().unwrap();
        rec.restore_pending = false;
        write_swarm(new.path(), &rec).unwrap();
        let node = an_identity().libp2p_peer_id.to_string();
        let code = Invite::from_magnet(&create_invite(new.path(), &swarm, &node, &[], HOUR * 1000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap()).unwrap().code;
        let mut rec = read_swarm(new.path(), &swarm).unwrap().unwrap();
        rec.restore_pending = true;
        write_swarm(new.path(), &rec).unwrap();
        let j = an_identity();
        assert_eq!(handle_enroll(new.path(), one_key_join(&swarm, &j, &code, &node, t), &node, &j.libp2p_peer_id.to_string(), t).status, EnrollStatus::Busy);
        let r = handle_enroll(new.path(), one_key_join(&swarm, &j, "ffff", &node, t), &node, &j.libp2p_peer_id.to_string(), t);
        assert_eq!((r.status, r.message.as_str()), (EnrollStatus::Refused, "not approved"));
    }

    /// Review #8: a guest, or a member while automatic renewal is off, joining again through a
    /// self-approving link waits for the owner (its old pass untouched); a new device still gets in.
    #[test]
    fn a_self_approving_link_doesnt_renew_a_guest() {
        use openhydra_network::swarm_enroll::{EnrollStatus, Invite};
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let node = an_identity().libp2p_peer_id.to_string();
        let t = now_unix_ms();
        let code = Invite::from_magnet(&create_invite(owner.path(), &swarm, &node, &[], HOUR * 1000, true, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap()).unwrap().code;
        let join = |who: &Identity| handle_enroll(owner.path(), one_key_join(&swarm, who, &code, &node, t), &node, &who.libp2p_peer_id.to_string(), t);
        let (g, m) = (an_identity(), an_identity());
        assert_eq!(join(&g).status, EnrollStatus::Approved);
        assert_eq!(join(&m).status, EnrollStatus::Approved);
        set_member_renewable(owner.path(), &swarm, &our_pk(&g), false).unwrap();
        let before = read_swarm(owner.path(), &swarm).unwrap().unwrap().members.iter().find(|x| x.member_public_key == our_pk(&g)).unwrap().clone();
        // Its outbox pass from the first join would hand it over again: clear it, as after collecting.
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        rec.outbox.clear();
        write_swarm(owner.path(), &rec).unwrap();
        assert_eq!(join(&g).status, EnrollStatus::Pending, "a guest waits for the owner");
        let after = read_swarm(owner.path(), &swarm).unwrap().unwrap().members.iter().find(|x| x.member_public_key == our_pk(&g)).unwrap().clone();
        assert_eq!(after, before, "its old pass isn't replaced");
        set_auto_renew(owner.path(), &swarm, false).unwrap();
        assert_eq!(join(&m).status, EnrollStatus::Pending, "a member while auto-renew is off");
        assert_eq!(join(&an_identity()).status, EnrollStatus::Approved, "a new device still gets in");
    }

    /// Review #11, #12, #13: the reach rule the invite-maker uses; a join that can't go on by
    /// itself; a group key that isn't one is refused by name.
    #[test]
    fn reach_join_ended_and_group_key_checks() {
        let relay = serde_json::json!({"relay_reservations": ["/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wQfB4e4Yy3XhQb1fJ1v8RKzMZ6pNnA7c6GmvAEqMq"], "external_addrs": [], "listen_addrs": []});
        let direct = serde_json::json!({"relay_reservations": [], "external_addrs": ["/ip4/203.0.113.9/tcp/4001"], "listen_addrs": [], "kad_server_mode": true});
        let none = serde_json::json!({"relay_reservations": [], "external_addrs": [], "listen_addrs": []});
        assert_eq!((reach_how(&relay), reach_how(&direct), reach_how(&none)), (Some("relay"), Some("direct"), None));
        for n in [&relay, &direct, &none] {
            assert_eq!(reach_how(n).is_some(), invite_addrs_checked(n, false).is_ok(), "the invite-maker's rule: {n}");
        }
        let t = now_unix_ms();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let inv = create_invite(owner.path(), &swarm, &an_identity().libp2p_peer_id.to_string(), &[], HOUR * 1000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap();
        let member = tempfile::tempdir().unwrap();
        request_join(member.path(), &inv, &an_identity(), None, None, "x", t).unwrap();
        let ended = || read_swarm(member.path(), &swarm).unwrap().unwrap().to_view().join_ended;
        assert!(!ended());
        for (msg, end) in [("owner not reachable", false), ("waiting for the owner to approve", false), (JOIN_INVITE_EXPIRED, true), ("refused: not approved", true), (JOIN_TOO_OLD, true)] {
            note_join(member.path(), &swarm, msg);
            assert_eq!(ended(), end, "{msg}");
        }
        let keys = tempfile::tempdir().unwrap();
        let k = keys.path().join("c.key");
        for bad in ["abc", &"g".repeat(64), &"a".repeat(63)] {
            assert_eq!(request_bundle_at(&[("consume", &k)], bad, "x", t).unwrap_err(), openhydra_network::swarm_enroll::BAD_GROUP_KEY);
            assert_eq!(enroll_request_at(&k, bad, "x", t).unwrap_err(), openhydra_network::swarm_enroll::BAD_GROUP_KEY);
        }
        request_bundle_at(&[("consume", &k)], "", "x", t).unwrap();
        let (b, _) = request_bundle_at(&[("consume", &k)], &swarm.to_ascii_uppercase(), "x", t).unwrap();
        assert_eq!(preview_request_code(&b).unwrap().swarm_public_key, swarm, "upper case taken, lower-cased");
    }


    // ── third review, 8 Dec 2026 ──

    /// M1: a member that opens an invite for its own group is told it is in already, and keeps
    /// renewing; a record a pre-fix build left with an ended join over its own device statement
    /// renews again once that join is cleared.
    #[test]
    fn opening_an_invite_for_ones_own_group_doesnt_strand_renewal() {
        use openhydra_network::swarm_enroll::{sign_renew, EnrollStatus};
        let t = now_unix_ms();
        let w = join_two_keys(false, DEFAULT_MEMBER_CAPS);
        approve_pending(w.owner.path(), &w.swarm, &our_pk(&w.c), None, 3600, t).unwrap();
        let j = read_swarm(w.member.path(), &w.swarm).unwrap().unwrap().join.unwrap();
        let r = handle_enroll(w.owner.path(), join_wire(&j, &w.node, &w.c, t), &w.node, &w.c.libp2p_peer_id.to_string(), t);
        store_online_credentials(w.member.path(), &w.swarm, &r.credentials, r.keychain.as_ref(), &[&w.c, &w.p], "", t).unwrap();
        let rec = read_swarm(w.member.path(), &w.swarm).unwrap().unwrap();
        assert!(rec.join.is_none() && holds_live_pass(&rec, t));
        let own_statement = rec.device_statement.clone().unwrap();
        // A new invite for the same group: refused, nothing changed.
        let inv = create_invite(w.owner.path(), &w.swarm, &w.node, &[], HOUR * 1000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap();
        assert_eq!(request_join(w.member.path(), &inv, &w.c, Some(&w.p), None, "laptop", t).unwrap_err(), ALREADY_IN_GROUP);
        assert_eq!(read_swarm(w.member.path(), &w.swarm).unwrap().unwrap(), rec);
        // A record as the pre-fix build left it: a re-join, refused, its statement over the device's.
        let mut bad = rec.clone();
        let other = an_identity();
        let st2 = openhydra_network::swarm_enroll::DeviceStatement::sign(&w.swarm, &"cd".repeat(32), t, &[&w.c.keypair, &other.keypair]).unwrap();
        bad.device_statement = Some(st2.clone());
        bad.join = Some(PendingJoin { requests: vec![], roles: vec![], code: String::new(), statement: Some(st2), declined: vec![], invite_expires_at: 0, started_at: t, last_message: "refused: not approved".into() });
        write_swarm(w.member.path(), &bad).unwrap();
        // Its device renewal now fails (the statement isn't the owner's record of it)…
        assert!(clear_ended_join(w.member.path(), &w.swarm, t));
        let fixed = read_swarm(w.member.path(), &w.swarm).unwrap().unwrap();
        assert!(fixed.join.is_none() && fixed.device_statement.is_none(), "the ended join and its statement go");
        // …and renewing key by key works again.
        let cred = fixed.credential.clone().unwrap();
        let r = handle_enroll(w.owner.path(), sign_renew(cred, &w.node, t + 1, &w.c.keypair).unwrap(), &w.node, &w.c.libp2p_peer_id.to_string(), t + 1);
        assert_eq!(r.status, EnrollStatus::Approved, "{}", r.message);
        // A join still asking, or with no live pass, isn't cleared.
        let mut asking = rec.clone();
        asking.join = Some(PendingJoin { last_message: "waiting for the owner to approve".into(), ..bad.join.clone().unwrap() });
        write_swarm(w.member.path(), &asking).unwrap();
        assert!(!clear_ended_join(w.member.path(), &w.swarm, t));
        assert!(!clear_ended_join(w.member.path(), &w.swarm, u64::MAX), "no live pass (all expired): kept, it shows ended");
        assert_eq!(own_statement.code(), rec.to_view().device_code.unwrap());
    }

    /// M2: approving a guest again (online or from a request code) keeps it a guest; the waiting
    /// row and the request-code preview say what it is.
    #[test]
    fn approving_a_guest_again_keeps_it_a_guest() {
        use openhydra_network::swarm_enroll::{EnrollStatus, Invite};
        let t = now_unix_ms();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let node = an_identity().libp2p_peer_id.to_string();
        let g = an_identity();
        approve_member(owner.path(), &swarm, &build_enrollment_request(&g, &swarm, "g", t).unwrap().magnet, "g", 3600, t).unwrap();
        set_member_renewable(owner.path(), &swarm, &our_pk(&g), false).unwrap();
        let renewable = || read_swarm(owner.path(), &swarm).unwrap().unwrap().members.iter().find(|m| m.member_public_key == our_pk(&g)).unwrap().renewable;
        // From a request code.
        let code = build_enrollment_request(&g, &swarm, "g", t).unwrap().magnet;
        assert_eq!(preview_request_code_in(owner.path(), &code, Some(&swarm)).unwrap().existing.as_deref(), Some("guest"));
        approve_request_codes(owner.path(), &swarm, &[(code, CAP_SERVE)], "g", 3600, None, t).unwrap();
        assert!(!renewable(), "still a guest");
        // Online, through a hand-approved invite.
        let ic = Invite::from_magnet(&create_invite(owner.path(), &swarm, &node, &[], HOUR * 1000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap()).unwrap().code;
        assert_eq!(handle_enroll(owner.path(), one_key_join(&swarm, &g, &ic, &node, t), &node, &g.libp2p_peer_id.to_string(), t).status, EnrollStatus::Pending);
        let v = read_swarm(owner.path(), &swarm).unwrap().unwrap().to_view();
        assert_eq!(v.pending[0].existing.as_deref(), Some("guest"));
        assert_eq!(preview_pending_approval(owner.path(), &swarm, &our_pk(&g), None, t).unwrap().existing, Some("guest"));
        approve_pending(owner.path(), &swarm, &our_pk(&g), None, 3600, t).unwrap();
        assert!(!renewable(), "still a guest");
        // A member reads "member"; a stranger none.
        let m = an_identity();
        approve_member(owner.path(), &swarm, &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap();
        assert_eq!(preview_request_code_in(owner.path(), &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, Some(&swarm)).unwrap().existing.as_deref(), Some("member"));
        assert_eq!(preview_request_code_in(owner.path(), &build_enrollment_request(&an_identity(), &swarm, "x", t).unwrap().magnet, Some(&swarm)).unwrap().existing, None);
    }

    /// M3, owner side: a refusal says whether asking again helps: a clock off and a full waiting
    /// list do; not approved doesn't.
    #[test]
    fn the_owner_says_which_refusals_fix_themselves() {
        use openhydra_network::swarm_enroll::{code_hash, DeviceStatement, DialProof, EnrollStatus, EnrollWire, Invite, RefusalKind};
        let t = now_unix_ms();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let node = an_identity().libp2p_peer_id.to_string();
        let code = Invite::from_magnet(&create_invite(owner.path(), &swarm, &node, &[], HOUR * 1000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap()).unwrap().code;
        let d = an_identity();
        // A proof 10 minutes off: Clock.
        let st = DeviceStatement::sign(&swarm, &code_hash(&swarm, &code), t, &[&d.keypair]).unwrap();
        let proof = DialProof::sign(&node, Some(&st), t + 10 * 60_000, &d.keypair).unwrap();
        let w = EnrollWire::Join { requests: vec![build_enrollment_request(&d, &swarm, "d", t).unwrap().request], roles: vec!["both".into()], statement: Some(st), proof: Some(proof) };
        let r = handle_enroll(owner.path(), w, &node, &d.libp2p_peer_id.to_string(), t);
        assert_eq!((r.status, r.refusal), (EnrollStatus::Refused, Some(RefusalKind::Clock)));
        // A statement far ahead: Clock.
        let r = handle_enroll(owner.path(), one_key_join(&swarm, &d, &code, &node, t + 20 * 60_000), &node, &d.libp2p_peer_id.to_string(), t);
        assert_eq!(r.refusal, Some(RefusalKind::Clock), "{}", r.message);
        // Eight devices waiting: the ninth is Full.
        for _ in 0..MAX_PENDING_PER_INVITE {
            let x = an_identity();
            assert_eq!(handle_enroll(owner.path(), one_key_join(&swarm, &x, &code, &node, t), &node, &x.libp2p_peer_id.to_string(), t).status, EnrollStatus::Pending);
        }
        let r = handle_enroll(owner.path(), one_key_join(&swarm, &d, &code, &node, t), &node, &d.libp2p_peer_id.to_string(), t);
        assert_eq!(r.refusal, Some(RefusalKind::Full), "{}", r.message);
        // No such invite: final.
        let r = handle_enroll(owner.path(), one_key_join(&swarm, &d, "ffff", &node, t), &node, &d.libp2p_peer_id.to_string(), t);
        assert!(r.status == EnrollStatus::Refused && !r.retry_helps());
    }

    /// L1: the owner's words in a join are cleaned and bounded; the record isn't rewritten when only
    /// what was cut off differs.
    #[test]
    fn a_joins_owner_text_is_cleaned_and_bounded() {
        let t = now_unix_ms();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let inv = create_invite(owner.path(), &swarm, &an_identity().libp2p_peer_id.to_string(), &[], HOUR * 1000, false, DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap();
        let member = tempfile::tempdir().unwrap();
        request_join(member.path(), &inv, &an_identity(), None, None, "x", t).unwrap();
        let long = format!("refused: a\nb\u{7}{}", "x".repeat(5000));
        note_join(member.path(), &swarm, &long);
        let m = read_swarm(member.path(), &swarm).unwrap().unwrap().join.unwrap().last_message;
        assert_eq!(m.chars().count(), REASON_MAX_CHARS);
        assert!(!m.chars().any(char::is_control) && m.starts_with("refused: ab"));
        let path = member.path().join(format!("{swarm}.json"));
        let before = std::fs::metadata(&path).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        note_join(member.path(), &swarm, &format!("{long}yyyy"));
        assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), before, "only the cut-off tail differs: not rewritten");
    }

    /// L2, L9, L4: bare codes get a bundle's checks and are approved all or nothing; codes match
    /// whatever their spacing or case.
    #[test]
    fn bare_codes_are_checked_and_all_or_nothing() {
        let t = now_unix_ms();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let (a, b) = (an_identity(), an_identity());
        let code = |who: &Identity, at: u64| build_enrollment_request(who, &swarm, "x", at).unwrap().magnet;
        assert_eq!(approve_request_codes(owner.path(), &swarm, &[(code(&a, t - REQUEST_CODE_MAX_AGE_MS - 1), CAP_SERVE)], "x", 3600, None, t).unwrap_err(), "this request code is too old; ask them to make a new one");
        assert!(approve_request_codes(owner.path(), &swarm, &[(code(&a, t + 10 * 60_000), CAP_SERVE)], "x", 3600, None, t).unwrap_err().contains("dated ahead"));
        let mut rec = read_swarm(owner.path(), &swarm).unwrap().unwrap();
        rec.denied.push((our_pk(&b), t));
        write_swarm(owner.path(), &rec).unwrap();
        // The second key was turned down: neither is approved.
        assert!(approve_request_codes(owner.path(), &swarm, &[(code(&a, t), CAP_SERVE), (code(&b, t), CAP_PROVIDE)], "x", 3600, None, t).unwrap_err().contains("turned this device down"));
        assert!(read_swarm(owner.path(), &swarm).unwrap().unwrap().members.is_empty(), "nothing half-approved");
        // A bad second code (not a code at all): nothing written either.
        assert!(approve_request_codes(owner.path(), &swarm, &[(code(&a, t), CAP_SERVE), ("openhydra:enroll:zz".into(), CAP_PROVIDE)], "x", 3600, None, t).is_err());
        assert!(read_swarm(owner.path(), &swarm).unwrap().unwrap().members.is_empty());
        // The second code is for another group: refused inside the approval, nothing written.
        let other = create_swarm(owner.path(), "B", t).unwrap().swarm_public_key;
        let c = an_identity();
        let for_b = build_enrollment_request(&c, &other, "x", t).unwrap().magnet;
        assert!(approve_request_codes(owner.path(), &swarm, &[(code(&a, t), CAP_SERVE), (for_b, CAP_PROVIDE)], "x", 3600, None, t).unwrap_err().contains("different swarm"));
        assert!(read_swarm(owner.path(), &swarm).unwrap().unwrap().members.is_empty(), "the first isn't kept");
        assert_eq!(approve_request_codes(owner.path(), &swarm, &[(code(&a, t), CAP_SERVE)], "x", 3600, None, t).unwrap().len(), 1);
        assert!(codes_match("abcd 1234\u{a0}EF56 7890", "ABCD1234EF567890") && !codes_match("ABCD", "ABCE") && !codes_match("", ""));
    }

    /// L3: a pass bundle is stored all or nothing: a later pass that isn't for this computer's key
    /// leaves nothing stored.
    #[test]
    fn a_pass_bundle_is_stored_all_or_nothing() {
        let t = now_unix_ms();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let keys = tempfile::tempdir().unwrap();
        let path = |n: &str| keys.path().join(format!("{n}.key"));
        let (code, _) = request_bundle_at(&[("consume", &path("c")), ("provide", &path("p"))], &swarm, "x", t).unwrap();
        let a = approve_request_bundle(owner.path(), &swarm, &code, "x", 3600, DEFAULT_MEMBER_CAPS, None, t).unwrap();
        let m = tempfile::tempdir().unwrap();
        // The provider pass would be checked against another key: refused, the consumer pass not kept.
        assert!(accept_pass_bundle(m.path(), &a.bundle, |k| if k == "provider" { path("other") } else { path("c") }, "", t).unwrap_err().contains("provide pass"));
        assert!(read_swarm(m.path(), &swarm).unwrap().is_none(), "nothing half-stored");
    }

    /// L8, L10: a hand renewal while auto-renew is on is refused; limits on a device that only
    /// serves are refused.
    #[test]
    fn hand_renewal_and_limits_refuse_what_does_nothing() {
        let t = now_unix_ms();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let (m, p) = (an_identity(), an_identity());
        approve_member(owner.path(), &swarm, &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap();
        assert_eq!(allow_renewal(owner.path(), &swarm, &our_pk(&m)).unwrap_err(), RENEWS_BY_ITSELF);
        set_auto_renew(owner.path(), &swarm, false).unwrap();
        allow_renewal(owner.path(), &swarm, &our_pk(&m)).unwrap();
        approve_member_with_caps(owner.path(), &swarm, &build_enrollment_request(&p, &swarm, "p", t).unwrap().magnet, "p", 3600, CAP_PROVIDE, t).unwrap();
        let l = MemberLimits::cleaned(Some(&["ops".into()]), None).unwrap();
        assert_eq!(set_member_limits(owner.path(), &swarm, &our_pk(&p), &l).unwrap_err(), ONLY_SERVES);
        set_member_limits(owner.path(), &swarm, &our_pk(&m), &l).unwrap();
    }

    /// Weak spots the third review named: a dropped statement is refused where it is used (preview
    /// and approval), and a restoring owner gives a stranger's Poll and a revoked member's Renew the
    /// one refusal.
    #[test]
    fn a_dropped_statement_and_a_restoring_owners_poll_are_refused() {
        use openhydra_network::swarm_enroll::{sign_renew, EnrollStatus, EnrollWire, RequestBundle};
        let t = now_unix_ms();
        let owner = tempfile::tempdir().unwrap();
        let swarm = create_swarm(owner.path(), "Acme", 1_000).unwrap().swarm_public_key;
        let keys = tempfile::tempdir().unwrap();
        let (code, _) = request_bundle_at(&[("consume", &keys.path().join("c.key"))], &swarm, "x", t).unwrap();
        let mut b = RequestBundle::from_magnet(&code).unwrap();
        b.statement = None;
        let dropped = b.to_magnet().unwrap();
        assert!(preview_request_code(&dropped).unwrap_err().contains("must bind its keys"));
        assert!(approve_request_bundle(owner.path(), &swarm, &dropped, "x", 3600, CAP_SERVE, None, t).unwrap_err().contains("must bind its keys"));
        // Restoring: a stranger's Poll and a revoked member's Renew get "not approved".
        let pass = "copper lantern orbit meadow";
        let m = an_identity();
        let cm = approve_member(owner.path(), &swarm, &build_enrollment_request(&m, &swarm, "m", t).unwrap().magnet, "m", 3600, t).unwrap().credential;
        revoke_member(owner.path(), &swarm, &our_pk(&m)).unwrap();
        let backup = export_backup(owner.path(), &swarm, pass, t).unwrap();
        let new = tempfile::tempdir().unwrap();
        import_backup(new.path(), &backup, pass, false).unwrap();
        let me = "owner-node";
        let r = handle_enroll(new.path(), sign_renew(cm, me, t, &m.keypair).unwrap(), me, &m.libp2p_peer_id.to_string(), t);
        assert_eq!((r.status, r.message.as_str()), (EnrollStatus::Refused, "not approved"), "a revoked member");
        let s = an_identity();
        let r = handle_enroll(new.path(), EnrollWire::Poll { swarm_public_key: swarm.clone(), member_keys: vec![our_pk(&s)] }, me, &s.libp2p_peer_id.to_string(), t);
        assert_eq!((r.status, r.message.as_str()), (EnrollStatus::Refused, "not approved"), "a stranger's poll");
    }
}
