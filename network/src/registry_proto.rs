//! C7: the `/openhydra/registry/1.0.0` query protocol.
//!
//! A tiny request/response protocol a consumer uses to ask a bootstrap "who serves model X?".
//! The bootstrap answers from its [`crate::registry::ProviderRegistry`] — the verified
//! `PROVIDER_ANNOUNCE` records it has retained. This makes discovery reliable across NATs, where
//! the D-sized gossipsub mesh does not forward a provider's advert to the specific consumer and
//! the NAT'd provider's DHT `put_record` times out.
//!
//! Trust: the records returned are the providers' own **self-signed** [`PeerRecord`]s. The
//! bootstrap already ran `dht::pex_record_is_authentic` on ingest, but it is not a trust anchor —
//! the consumer MUST re-verify each record (`dht::verify_peer_record`) before dialing it. This
//! protocol only conveys signed records; it never vouches for them.
//!
//! Framing mirrors [`crate::proxy`]: a `u32` big-endian length prefix + a JSON body. Payloads
//! are tiny (a model id; a handful of signed records), so the size cap is far below the proxy's.

use std::io;

use async_trait::async_trait;
use futures::prelude::*;
use libp2p::request_response::{self, Codec, ProtocolSupport};
use libp2p::StreamProtocol;

use crate::types::PeerRecord;

/// The wire protocol id. A bootstrap answers it; a consumer asks.
pub const REGISTRY_PROTOCOL: StreamProtocol = StreamProtocol::new("/openhydra/registry/1.0.0");

/// Registry payloads are tiny — a model id and a few signed records. Cap well below the proxy's
/// 100 MB: a registry peer never moves bulk data, so any larger declared length is junk and is
/// rejected before we read a body.
const MAX_MSG_SIZE: usize = 1024 * 1024;
/// A query is a model id: a request frame above this is junk. Read at the 1 MB reply cap, 100
/// streams a connection could make a bootstrap buffer 100 MB each (review 2026-10-29). Private-swarm
/// blobs, which are bigger, have their own protocol ([`crate::swarm_proto`]; fix plan D7).
const MAX_REQUEST_SIZE: usize = 4 * 1024;

/// A consumer's "who serves this model?" query, or (phase 2b) a request for a page of the
/// catalogue: every model listed, with how many providers serve it.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct RegistryQuery {
    pub model_id: String,
    /// A catalogue page instead (`model_id` is then empty). A bootstrap that doesn't know this
    /// field (0.3.25 and before) answers with no records and no `catalogue`, which tells the
    /// consumer it can't read the list there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalogue: Option<CatalogueQuery>,
    /// A page of the asker's peer bootstrap's own registry instead (1 Dec 2026): what one bootstrap
    /// asks the others it is configured with, so each lists the providers connected to any of them.
    /// Answered only to a configured peer; anyone else, and a bootstrap that doesn't know the field,
    /// answers with no `sync`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync: Option<SyncQuery>,
    /// A peer bootstrap's "provider gone" check (review 1 Dec): the fresh entries this provider (a
    /// libp2p id) announced to the answering bootstrap directly, none of its copies. Answered only
    /// to a configured peer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direct_of: Option<String>,
}

/// Which page of a peer bootstrap's registry to send: the entries after `after` in (model id,
/// provider id) order.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SyncQuery {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<SyncCursor>,
}

/// A place in a registry's (model id, provider id) order.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct SyncCursor {
    pub model_id: String,
    pub peer_id: String,
}

/// One entry of a peer bootstrap's registry: the provider's own signed record, the network it
/// announced from there (its IPv4 address or IPv6 /64, which the receiver counts against the same
/// per-network caps), and how long ago that bootstrap last heard it (so the copy expires when the
/// original does).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SyncItem {
    pub record: PeerRecord,
    pub origin: String,
    pub age_ms: u64,
}

/// A page of a peer bootstrap's registry: only the entries of providers connected to it directly,
/// never ones it learnt from another bootstrap (the bootstraps are a full mesh, so one hop reaches
/// every one, and nothing goes round in a loop).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SyncPage {
    pub items: Vec<SyncItem>,
    /// Where the next page starts; none on the last page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<SyncCursor>,
}

/// Registry entries per sync page: a stored record is at most
/// [`crate::registry::MAX_STORED_RECORD_BYTES`] (8 KB), so a page stays under half the 1 MB reply
/// cap (64 came to just over half). A full registry (8,192 entries) is 171 pages.
pub const SYNC_PAGE: usize = 48;

/// Which catalogue page to send.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CatalogueQuery {
    /// The page after this model id (none: the first page).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    /// The tag of the catalogue the consumer holds: when it is still current, the reply says so
    /// and carries no entries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub if_none_match: Option<String>,
}

/// One catalogue line: a model and how many fresh providers it has (when the catalogue was built: the
/// count isn't in the tag, see [`catalogue_tag`]).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CatalogueEntry {
    pub model_id: String,
    pub providers: u32,
}

/// A page of the catalogue.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CataloguePage {
    pub entries: Vec<CatalogueEntry>,
    /// The model id to ask the next page after; none on the last page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<String>,
    /// The whole catalogue's tag ([`catalogue_tag`]).
    pub tag: String,
    /// The consumer's `if_none_match` is current: nothing changed, no entries sent.
    #[serde(default)]
    pub unchanged: bool,
}

/// The bootstrap's answer: the fresh, verified-on-ingest provider records it holds for the model,
/// or a catalogue page.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct RegistryReply {
    pub records: Vec<PeerRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalogue: Option<CataloguePage>,
    /// A catalogue query this bootstrap won't answer now: it is rate-limiting the asker, or it
    /// started too recently to hold the whole list (providers re-announce every 2 minutes). Ask
    /// again after this many seconds, here or elsewhere. Without it a refusal looked exactly like
    /// a bootstrap with no catalogue (adversarial review 29 Nov). Older peers (0.3.25) don't
    /// know the field and skip it; it is left off the wire when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_s: Option<u32>,
    /// A page of this bootstrap's registry, for a peer bootstrap's sync query.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync: Option<SyncPage>,
    /// The bootstrap's clock (unix ms) when it answered, on every reply (1 Dec 2026): a node compares
    /// it with its own to say when its clock is off far enough that its records are refused
    /// (`crate::clock_skew`). Never used to set anything.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_time_ms: Option<u64>,
}

/// Catalogue lines per page: about 100 KB of JSON at most (model ids are short), far under the
/// 1 MB a consumer reads.
pub const CATALOGUE_PAGE: usize = 1_000;

/// A short tag for the whole catalogue `entries`: it changes when a model joins or leaves the list,
/// and only then. It used to cover each model's provider count as well, so it changed whenever any
/// provider anywhere joined or left, and on a busy network a consumer's "is my list current?" got
/// the whole list again nearly every time (adversarial review 29 Nov). The counts still travel in
/// the entries, for compatibility; a list with stale counts is still the right list.
pub fn catalogue_tag(entries: &[CatalogueEntry]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for e in entries {
        h.update(e.model_id.as_bytes());
        h.update([0]);
    }
    hex::encode(&h.finalize()[..8])
}

/// The page of `entries` (sorted by model id) that `q` asks for.
pub fn catalogue_page(entries: &[CatalogueEntry], q: &CatalogueQuery) -> CataloguePage {
    catalogue_page_tagged(entries, &catalogue_tag(entries), q)
}

/// [`catalogue_page`] with `entries`' tag ([`catalogue_tag`]) already worked out: a bootstrap keeps
/// it with the catalogue it built, rather than hashing the whole list again for every page.
///
/// Paging is by model id (`after`), not by position, so it stays well-formed when the catalogue
/// changes between a consumer's pages: no id is sent twice, none present throughout is skipped, and
/// a later page's tag differs from the first's. A consumer that sees the tag change mid-pull should
/// start the pull again (the consumer side does).
pub fn catalogue_page_tagged(entries: &[CatalogueEntry], tag: &str, q: &CatalogueQuery) -> CataloguePage {
    let tag = tag.to_owned();
    if q.if_none_match.as_deref() == Some(tag.as_str()) {
        return CataloguePage { entries: Vec::new(), next: None, tag, unchanged: true };
    }
    let start = match &q.after {
        Some(after) => entries.partition_point(|e| e.model_id.as_str() <= after.as_str()),
        None => 0,
    };
    let page: Vec<CatalogueEntry> = entries[start..].iter().take(CATALOGUE_PAGE).cloned().collect();
    let next = (start + page.len() < entries.len()).then(|| page.last().map(|e| e.model_id.clone())).flatten();
    CataloguePage { entries: page, next, tag, unchanged: false }
}

/// Read a `u32`-length-prefixed frame, bounded to [`MAX_MSG_SIZE`]. The length is
/// attacker-controlled, so it is checked before the (already ≤ 1 MB) body allocation.
async fn read_framed<T>(io: &mut T) -> io::Result<Vec<u8>>
where
    T: AsyncRead + Unpin + Send,
{
    read_framed_max(io, MAX_MSG_SIZE).await
}

/// [`read_framed`] with a cap of `max` bytes.
async fn read_framed_max<T>(io: &mut T, max: usize) -> io::Result<Vec<u8>>
where
    T: AsyncRead + Unpin + Send,
{
    let mut len_buf = [0u8; 4];
    io.read_exact(&mut len_buf).await?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len > max {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "registry message exceeds MAX_MSG_SIZE",
        ));
    }
    let mut buf = vec![0u8; len];
    io.read_exact(&mut buf).await?;
    Ok(buf)
}

async fn write_framed<T>(io: &mut T, data: &[u8]) -> io::Result<()>
where
    T: AsyncWrite + Unpin + Send,
{
    io.write_all(&(data.len() as u32).to_be_bytes()).await?;
    io.write_all(data).await?;
    io.flush().await
}

#[derive(Debug, Clone, Default)]
pub struct RegistryCodec;

#[async_trait]
impl Codec for RegistryCodec {
    type Protocol = StreamProtocol;
    type Request = RegistryQuery;
    type Response = RegistryReply;

    async fn read_request<T>(&mut self, _p: &Self::Protocol, io: &mut T) -> io::Result<Self::Request>
    where
        T: AsyncRead + Unpin + Send,
    {
        let bytes = read_framed_max(io, MAX_REQUEST_SIZE).await?;
        serde_json::from_slice(&bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    async fn read_response<T>(
        &mut self,
        _p: &Self::Protocol,
        io: &mut T,
    ) -> io::Result<Self::Response>
    where
        T: AsyncRead + Unpin + Send,
    {
        let bytes = read_framed(io).await?;
        serde_json::from_slice(&bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    async fn write_request<T>(
        &mut self,
        _p: &Self::Protocol,
        io: &mut T,
        req: Self::Request,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let bytes = serde_json::to_vec(&req)?;
        write_framed(io, &bytes).await
    }

    async fn write_response<T>(
        &mut self,
        _p: &Self::Protocol,
        io: &mut T,
        resp: Self::Response,
    ) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let bytes = serde_json::to_vec(&resp)?;
        write_framed(io, &bytes).await
    }
}

/// Build the registry request/response behaviour.
///
/// `support` sets the role: consumers use [`ProtocolSupport::Outbound`] (ask only), bootstraps
/// use [`ProtocolSupport::Inbound`] (answer only). The 10 s timeout is generous for a
/// single-round-trip lookup against a connected bootstrap.
pub fn registry_behaviour(support: ProtocolSupport) -> request_response::Behaviour<RegistryCodec> {
    // 100 streams a connection, libp2p's default: requests are 4 KiB at most again (private-swarm
    // traffic moved to its own protocol; review F3: at 16, bootstraps' provider-gone checks failed).
    let config = request_response::Config::default().with_request_timeout(std::time::Duration::from_secs(10));
    request_response::Behaviour::new([(REGISTRY_PROTOCOL, support)], config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn query_roundtrips_through_the_codec() {
        let mut codec = RegistryCodec;
        let proto = REGISTRY_PROTOCOL;
        let mut buf = Vec::new();
        codec
            .write_request(&proto, &mut buf, RegistryQuery { model_id: "qwen2.5-coder:1.5b".into(), ..Default::default() })
            .await
            .unwrap();
        let mut io: &[u8] = &buf;
        let got = codec.read_request(&proto, &mut io).await.unwrap();
        assert_eq!(got.model_id, "qwen2.5-coder:1.5b");
    }

    #[tokio::test]
    async fn reply_roundtrips_records_through_the_codec() {
        let mut codec = RegistryCodec;
        let proto = REGISTRY_PROTOCOL;
        let reply = RegistryReply {
            records: vec![PeerRecord {
                peer_id: "p1".into(),
                model_id: "m1".into(),
                libp2p_peer_id: "12D3KooWabc".into(),
                ..Default::default()
            }],
            catalogue: None,
            retry_after_s: None,
            sync: None,
            server_time_ms: None,
            ..Default::default()
        };
        let mut buf = Vec::new();
        codec.write_response(&proto, &mut buf, reply).await.unwrap();
        let mut io: &[u8] = &buf;
        let got = codec.read_response(&proto, &mut io).await.unwrap();
        assert_eq!(got.records.len(), 1);
        assert_eq!(got.records[0].peer_id, "p1");
    }

    #[tokio::test]
    async fn a_request_frame_bigger_than_a_query_is_refused_before_its_body_is_read() {
        let mut wire = ((MAX_REQUEST_SIZE + 1) as u32).to_be_bytes().to_vec();
        wire.extend_from_slice(&[0u8; 8]);
        let mut io: &[u8] = &wire;
        let proto = StreamProtocol::new("/openhydra/registry/1.0.0");
        let err = RegistryCodec.read_request(&proto, &mut io).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        // A real query (a model id) still fits with plenty of room.
        assert!(serde_json::to_vec(&RegistryQuery { model_id: "x".repeat(512), ..Default::default() }).unwrap().len() < MAX_REQUEST_SIZE);
    }

    #[tokio::test]
    async fn read_framed_rejects_oversize_header() {
        // Declared length above the cap is refused before any body read.
        let mut wire = ((MAX_MSG_SIZE as u64 + 1) as u32).to_be_bytes().to_vec();
        wire.extend_from_slice(&[0u8; 8]);
        let mut io: &[u8] = &wire;
        let err = read_framed(&mut io).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    fn e(m: &str, n: u32) -> CatalogueEntry {
        CatalogueEntry { model_id: m.into(), providers: n }
    }

    /// The catalogue is read in pages, in model order, and a consumer whose copy is current is told
    /// so without the entries.
    #[test]
    fn the_catalogue_is_read_in_pages_and_an_unchanged_one_costs_a_line() {
        let all: Vec<CatalogueEntry> = (0..2_500).map(|i| e(&format!("m{i:05}"), 1 + i % 3)).collect();
        let mut got = Vec::new();
        let mut q = CatalogueQuery::default();
        let mut pages = 0;
        loop {
            let p = catalogue_page(&all, &q);
            assert!(!p.unchanged && p.entries.len() <= CATALOGUE_PAGE);
            pages += 1;
            got.extend(p.entries);
            match p.next {
                Some(n) => q.after = Some(n),
                None => break,
            }
        }
        assert_eq!(pages, 3);
        assert_eq!(got, all);
        let tag = catalogue_tag(&all);
        let p = catalogue_page(&all, &CatalogueQuery { after: None, if_none_match: Some(tag.clone()) });
        assert!(p.unchanged && p.entries.is_empty());
        // A model joining changes the tag.
        let mut more = all.clone();
        more.insert(7, e("m00006a", 1));
        assert_ne!(catalogue_tag(&more), tag);
        assert!(!catalogue_page(&more, &CatalogueQuery { after: None, if_none_match: Some(tag) }).unchanged);
        // Empty: one empty page.
        let p = catalogue_page(&[], &CatalogueQuery::default());
        assert!(p.entries.is_empty() && p.next.is_none());
    }

    /// Adversarial review 29 Nov: the tag covered provider counts, so it changed whenever any
    /// provider joined or left. It covers the model ids only now.
    #[test]
    fn the_tag_covers_the_model_ids_only() {
        let all: Vec<CatalogueEntry> = (0..50).map(|i| e(&format!("m{i:03}"), 1)).collect();
        let tag = catalogue_tag(&all);
        let mut busier = all.clone();
        busier[7].providers += 5;
        busier[30].providers = 9;
        assert_eq!(catalogue_tag(&busier), tag, "provider counts don't change it");
        let p = catalogue_page(&busier, &CatalogueQuery { after: None, if_none_match: Some(tag.clone()) });
        assert!(p.unchanged, "a consumer with the list is told it is current");
        let mut fewer = all.clone();
        fewer.remove(3);
        assert_ne!(catalogue_tag(&fewer), tag, "a model leaving does");
        // A precomputed tag gives the same page as one worked out per call.
        let q = CatalogueQuery { after: Some("m010".into()), if_none_match: None };
        assert_eq!(catalogue_page_tagged(&all, &tag, &q), catalogue_page(&all, &q));
    }

    /// The catalogue can change between a consumer's pages (providers come and go). Paging by model
    /// id keeps every page well-formed: nothing twice, nothing present throughout skipped, and the
    /// tag tells the consumer the list moved (it then pulls again: consumer side).
    #[test]
    fn paging_stays_well_formed_when_the_catalogue_changes_between_pages() {
        let before: Vec<CatalogueEntry> = (0..2_000).map(|i| e(&format!("m{:05}", i * 2), 1)).collect();
        let first = catalogue_page(&before, &CatalogueQuery::default());
        assert_eq!(first.entries.len(), CATALOGUE_PAGE);
        // Between pages: one model before the cut leaves, one after it joins, one after it leaves.
        let mut after: Vec<CatalogueEntry> = before.clone();
        after.retain(|x| x.model_id != "m00010" && x.model_id != "m03000");
        after.push(e("m02001", 1));
        after.sort_by(|a, b| a.model_id.cmp(&b.model_id));
        let second = catalogue_page(&after, &CatalogueQuery { after: first.next.clone(), if_none_match: None });
        assert_ne!(second.tag, first.tag, "the consumer can tell the list moved");
        let mut got: Vec<String> = first.entries.iter().chain(&second.entries).map(|x| x.model_id.clone()).collect();
        let n = got.len();
        got.dedup();
        assert_eq!(got.len(), n, "no id twice");
        assert!(got.windows(2).all(|w| w[0] < w[1]), "in order");
        for x in before.iter().filter(|x| after.contains(x)) {
            assert!(got.contains(&x.model_id), "{} present throughout, not skipped", x.model_id);
        }
        assert!(got.contains(&"m02001".to_string()), "one joining after the cut is seen");
        assert!(second.next.is_none());
    }

    /// A full page at the longest model id a record may carry stays far under the 1 MB a consumer
    /// reads ([`MAX_MSG_SIZE`]), through the real codec.
    #[tokio::test]
    async fn a_full_page_of_the_longest_ids_fits_the_reply_cap() {
        let max = openhydra_protocol::model_id::MAX_MODEL_ID_LEN;
        let all: Vec<CatalogueEntry> = (0..CATALOGUE_PAGE).map(|i| e(&format!("{i:06}{}", "m".repeat(max - 6)), u32::MAX)).collect();
        assert!(all.iter().all(|x| x.model_id.len() == max));
        let page = catalogue_page(&all, &CatalogueQuery::default());
        assert_eq!(page.entries.len(), CATALOGUE_PAGE);
        let reply = RegistryReply { records: Vec::new(), catalogue: Some(page), retry_after_s: None, sync: None, server_time_ms: None, ..Default::default() };
        let size = serde_json::to_vec(&reply).unwrap().len();
        assert!(size < MAX_MSG_SIZE / 4, "{size} bytes");
        let mut buf = Vec::new();
        RegistryCodec.write_response(&REGISTRY_PROTOCOL, &mut buf, reply).await.unwrap();
        let mut io: &[u8] = &buf;
        let got = RegistryCodec.read_response(&REGISTRY_PROTOCOL, &mut io).await.unwrap();
        assert_eq!(got.catalogue.unwrap().entries.len(), CATALOGUE_PAGE);
    }

    /// A full sync page of the largest records a registry stores stays under half the reply cap.
    #[tokio::test]
    async fn a_full_sync_page_of_the_largest_records_fits_the_reply_cap() {
        let max = crate::registry::MAX_STORED_RECORD_BYTES;
        let big = |i: usize| {
            let mut r = PeerRecord { peer_id: format!("p{i}"), model_id: "m".into(), ..Default::default() };
            let base = serde_json::to_vec(&r).unwrap().len();
            r.host = "h".repeat(max - base);
            assert_eq!(serde_json::to_vec(&r).unwrap().len(), max);
            r
        };
        let items: Vec<SyncItem> = (0..SYNC_PAGE)
            .map(|i| SyncItem { record: big(i), origin: "2001:db8:ffff:ffff".into(), age_ms: u64::MAX })
            .collect();
        let cursor = SyncCursor { model_id: "m".repeat(openhydra_protocol::model_id::MAX_MODEL_ID_LEN), peer_id: "p".repeat(64) };
        let reply = RegistryReply { sync: Some(SyncPage { items, next: Some(cursor.clone()) }), ..Default::default() };
        let size = serde_json::to_vec(&reply).unwrap().len();
        assert!(size < MAX_MSG_SIZE / 2, "{size} bytes");
        let mut buf = Vec::new();
        RegistryCodec.write_response(&REGISTRY_PROTOCOL, &mut buf, reply).await.unwrap();
        let mut io: &[u8] = &buf;
        let got = RegistryCodec.read_response(&REGISTRY_PROTOCOL, &mut io).await.unwrap();
        assert_eq!(got.sync.unwrap().items.len(), SYNC_PAGE);
        // And the query for the next page fits the request cap.
        let q = RegistryQuery { sync: Some(SyncQuery { after: Some(cursor) }), ..Default::default() };
        assert!(serde_json::to_vec(&q).unwrap().len() < MAX_REQUEST_SIZE);
    }

    /// 1 Dec: a sync query at a bootstrap from before it reads as a lookup of "" (no records, no
    /// `sync`), and a reply from one has no `sync`: the asker tries again later.
    #[test]
    fn sync_fields_are_compatible_with_older_bootstraps() {
        #[derive(serde::Serialize, serde::Deserialize)]
        struct OldQuery {
            model_id: String,
            #[serde(default)]
            catalogue: Option<CatalogueQuery>,
        }
        #[derive(serde::Serialize, serde::Deserialize)]
        struct OldReply {
            records: Vec<PeerRecord>,
            #[serde(default)]
            catalogue: Option<CataloguePage>,
            #[serde(default)]
            retry_after_s: Option<u32>,
        }
        let q = RegistryQuery { sync: Some(SyncQuery::default()), ..Default::default() };
        let old: OldQuery = serde_json::from_slice(&serde_json::to_vec(&q).unwrap()).unwrap();
        assert_eq!(old.model_id, "");
        assert!(old.catalogue.is_none());
        let r: RegistryReply = serde_json::from_slice(&serde_json::to_vec(&OldReply { records: Vec::new(), catalogue: None, retry_after_s: None }).unwrap()).unwrap();
        assert!(r.sync.is_none());
        // Nothing new on the wire when unset.
        assert_eq!(serde_json::to_string(&RegistryQuery { model_id: "m".into(), ..Default::default() }).unwrap(), r#"{"model_id":"m"}"#);
        assert!(!serde_json::to_string(&RegistryReply::default()).unwrap().contains("sync"));
    }

    /// The 0.3.25 shapes, copied as they were (before the catalogue fields), read what this build
    /// writes and are read by it.
    #[test]
    fn old_peers_structs_read_and_are_read() {
        #[derive(serde::Serialize, serde::Deserialize)]
        struct OldQuery {
            model_id: String,
        }
        #[derive(serde::Serialize, serde::Deserialize)]
        struct OldReply {
            records: Vec<PeerRecord>,
        }
        // An old consumer's query, at a new bootstrap: a plain model lookup.
        let q: RegistryQuery = serde_json::from_slice(&serde_json::to_vec(&OldQuery { model_id: "llama3".into() }).unwrap()).unwrap();
        assert_eq!(q.model_id, "llama3");
        assert!(q.catalogue.is_none());
        // A new consumer's catalogue query, at an old bootstrap: a lookup of "" (no records).
        let new_q = RegistryQuery { model_id: String::new(), catalogue: Some(CatalogueQuery { after: Some("m".into()), if_none_match: Some("t".into()) }), ..Default::default() };
        let old: OldQuery = serde_json::from_slice(&serde_json::to_vec(&new_q).unwrap()).unwrap();
        assert_eq!(old.model_id, "");
        // A new bootstrap's catalogue page, and its rate refusal, at an old consumer: no records.
        let page = RegistryReply { records: Vec::new(), catalogue: Some(catalogue_page(&[e("m", 1)], &CatalogueQuery::default())), retry_after_s: None, sync: None, server_time_ms: None, ..Default::default() };
        let old: OldReply = serde_json::from_slice(&serde_json::to_vec(&page).unwrap()).unwrap();
        assert!(old.records.is_empty());
        let old: OldReply = serde_json::from_slice(&serde_json::to_vec(&RegistryReply::default()).unwrap()).unwrap();
        assert!(old.records.is_empty());
        // An old bootstrap's reply, at a new consumer: no `catalogue` (it can't serve one).
        let rec = PeerRecord { peer_id: "p".into(), model_id: "m".into(), ..Default::default() };
        let r: RegistryReply = serde_json::from_slice(&serde_json::to_vec(&OldReply { records: vec![rec] }).unwrap()).unwrap();
        assert_eq!(r.records.len(), 1);
        assert!(r.catalogue.is_none());
    }

    /// "No `catalogue`" (an old bootstrap, or one refusing for the rate: try elsewhere) and "an empty
    /// catalogue" (nothing is served) stay distinct on the wire.
    #[test]
    fn no_catalogue_and_an_empty_catalogue_are_told_apart() {
        let none = serde_json::to_string(&RegistryReply::default()).unwrap();
        let empty = serde_json::to_string(&RegistryReply { records: Vec::new(), catalogue: Some(catalogue_page(&[], &CatalogueQuery::default())), retry_after_s: None, sync: None, server_time_ms: None, ..Default::default() }).unwrap();
        assert_ne!(none, empty);
        assert!(serde_json::from_str::<RegistryReply>(&none).unwrap().catalogue.is_none());
        let e = serde_json::from_str::<RegistryReply>(&empty).unwrap().catalogue.expect("Some(empty page)");
        assert!(e.entries.is_empty() && e.next.is_none() && !e.unchanged);
    }

    /// `retry_after_s` (adversarial review 29 Nov) in both directions: a 0.3.25 consumer reads a
    /// refusal as an empty reply, a new consumer reads a 0.3.25 reply as "no retry hint", and an
    /// unset hint stays off the wire (so an old peer's bytes are unchanged).
    #[test]
    fn retry_after_is_compatible_with_older_peers() {
        #[derive(serde::Serialize, serde::Deserialize)]
        struct OldReply {
            records: Vec<PeerRecord>,
            #[serde(default)]
            catalogue: Option<CataloguePage>,
        }
        let refusal = RegistryReply { records: Vec::new(), catalogue: None, retry_after_s: Some(7), sync: None, server_time_ms: None, ..Default::default() };
        let wire = serde_json::to_vec(&refusal).unwrap();
        let old: OldReply = serde_json::from_slice(&wire).unwrap();
        assert!(old.records.is_empty() && old.catalogue.is_none());
        let back: RegistryReply = serde_json::from_slice(&wire).unwrap();
        assert_eq!(back.retry_after_s, Some(7));
        assert!(back.catalogue.is_none());
        let from_old: RegistryReply = serde_json::from_slice(&serde_json::to_vec(&OldReply { records: Vec::new(), catalogue: None }).unwrap()).unwrap();
        assert_eq!(from_old.retry_after_s, None);
        assert!(!serde_json::to_string(&RegistryReply::default()).unwrap().contains("retry_after_s"));
    }

    /// Old and new peers read each other: a 0.3.25 query (no `catalogue`) still parses, a catalogue
    /// query still carries the model id old bootstraps read, and an old reply has no catalogue.
    #[test]
    fn catalogue_fields_are_compatible_with_older_peers() {
        let old: RegistryQuery = serde_json::from_str(r#"{"model_id":"llama3"}"#).unwrap();
        assert!(old.catalogue.is_none());
        let q = RegistryQuery { model_id: String::new(), catalogue: Some(CatalogueQuery::default()), ..Default::default() };
        let v: serde_json::Value = serde_json::to_value(&q).unwrap();
        assert_eq!(v["model_id"], "");
        let old_reply: RegistryReply = serde_json::from_str(r#"{"records":[]}"#).unwrap();
        assert!(old_reply.catalogue.is_none());
        assert_eq!(serde_json::to_string(&RegistryReply::default()).unwrap(), r#"{"records":[]}"#);
    }
}
