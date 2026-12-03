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

//! `/openhydra/swarm/1.0.0`: private-swarm traffic on a protocol of its own (fix plan D7, 2 Dec 2026).
//!
//! It used to ride the registry protocol, whose limits then had to grow for it: 32 KiB requests, and
//! 16 streams a connection, which made bootstraps report live providers as gone (review F3). Here it
//! has its own: requests up to 32 KiB (a sealed blob), 8 streams a connection; the registry is back
//! to 4 KiB and 100.
//!
//! Every answer is explicit ([`SwarmStatus`]): a node that doesn't speak this protocol fails the
//! request outright (unsupported protocol), and one that does says what it did, so an old node's or
//! a refused reply is never taken for "no blobs" (F11, F19). A refusal can carry `retry_after_s`.
//!
//! Bootstraps keep and answer blobs ([`SwarmRequest::Put`], [`SwarmRequest::Get`]) and share them
//! with each other ([`SwarmRequest::Sync`]); every node answers `Get` from what it holds (members
//! ask each other when no bootstrap has a swarm's blobs) and, on a swarm owner's node, takes
//! enrollment and renewal ([`SwarmRequest::Enroll`]).
//!
//! Framing as the registry's: a `u32` big-endian length, then JSON.

use std::io;

use async_trait::async_trait;
use futures::prelude::*;
use libp2p::request_response::{self, Codec, ProtocolSupport};
use libp2p::StreamProtocol;
use serde::{Deserialize, Serialize};

use crate::swarm_blob::SealedBlob;
use crate::swarm_store::{GetCursor, SyncCursor};

pub const SWARM_PROTOCOL: StreamProtocol = StreamProtocol::new("/openhydra/swarm/1.0.0");

/// A request is at most a sealed blob (16 KiB, about 22 KiB encoded) or an enrollment message.
pub const MAX_REQUEST_SIZE: usize = 32 * 1024;
/// A reply carries at most [`crate::swarm_store::MAX_REPLY_BYTES`] of blobs, plus their framing.
pub const MAX_REPLY_SIZE: usize = 1024 * 1024;
/// Streams one connection may have open at once (so a peer can make a node hold at most 256 KiB of
/// requests per connection).
pub const MAX_STREAMS: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SwarmRequest {
    /// Keep this blob in its uploader's slot (bootstraps).
    Put { blob: SealedBlob },
    /// The blobs filed under `tags` (from `uploaders` only, when not empty), from `after` on.
    Get {
        tags: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        uploaders: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        after: Option<GetCursor>,
    },
    /// A page of the blobs uploaded to a peer bootstrap directly since `after` (bootstraps, to a
    /// configured peer only).
    Sync {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        after: Option<SyncCursor>,
    },
    /// Online enrollment and renewal, to a swarm owner's node.
    Enroll { wire: crate::swarm_enroll::EnrollWire },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwarmStatus {
    /// Done: the blob kept, the page sent, the message taken.
    #[default]
    Ok,
    /// Not done, and `message` says why (a full store, a stale blob); with `retry_after_s` when it is
    /// worth asking again later (a rate).
    Refused,
    /// This node doesn't do that (a member asked to keep a blob; a node that takes no enrollments).
    NotHere,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwarmReply {
    pub status: SwarmStatus,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_s: Option<u32>,
    /// A `Get`'s blobs, and where the next page starts if more are left.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blobs: Vec<SealedBlob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<GetCursor>,
    /// A `Sync`'s page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync: Option<SyncPage>,
    /// An `Enroll`'s answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enroll: Option<crate::swarm_enroll::EnrollReply>,
}

impl SwarmReply {
    pub fn ok() -> Self {
        SwarmReply::default()
    }
    pub fn refused(why: impl Into<String>) -> Self {
        SwarmReply { status: SwarmStatus::Refused, message: why.into(), ..Default::default() }
    }
    pub fn later(why: impl Into<String>, secs: u32) -> Self {
        SwarmReply { status: SwarmStatus::Refused, message: why.into(), retry_after_s: Some(secs.max(1)), ..Default::default() }
    }
    pub fn not_here(why: impl Into<String>) -> Self {
        SwarmReply { status: SwarmStatus::NotHere, message: why.into(), ..Default::default() }
    }
}

/// One blob of a peer bootstrap's sync page, with its uploader's network.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncItem {
    pub blob: SealedBlob,
    pub network: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncPage {
    pub items: Vec<SyncItem>,
    /// Where to ask from next (now, when `more`; else at the next pass).
    pub cursor: SyncCursor,
}

#[derive(Debug, Clone, Default)]
pub struct SwarmCodec;

async fn read_framed<T>(io: &mut T, max: usize) -> io::Result<Vec<u8>>
where
    T: AsyncRead + Unpin + Send,
{
    let mut len = [0u8; 4];
    io.read_exact(&mut len).await?;
    let n = u32::from_be_bytes(len) as usize;
    if n > max {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "swarm message over its size cap"));
    }
    let mut buf = vec![0u8; n];
    io.read_exact(&mut buf).await?;
    Ok(buf)
}

async fn write_framed<T>(io: &mut T, data: &[u8]) -> io::Result<()>
where
    T: AsyncWrite + Unpin + Send,
{
    io.write_all(&(data.len() as u32).to_be_bytes()).await?;
    io.write_all(data).await?;
    io.close().await
}

fn invalid(e: serde_json::Error) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e)
}

#[async_trait]
impl Codec for SwarmCodec {
    type Protocol = StreamProtocol;
    type Request = SwarmRequest;
    type Response = SwarmReply;

    async fn read_request<T>(&mut self, _p: &Self::Protocol, io: &mut T) -> io::Result<Self::Request>
    where
        T: AsyncRead + Unpin + Send,
    {
        serde_json::from_slice(&read_framed(io, MAX_REQUEST_SIZE).await?).map_err(invalid)
    }

    async fn read_response<T>(&mut self, _p: &Self::Protocol, io: &mut T) -> io::Result<Self::Response>
    where
        T: AsyncRead + Unpin + Send,
    {
        serde_json::from_slice(&read_framed(io, MAX_REPLY_SIZE).await?).map_err(invalid)
    }

    async fn write_request<T>(&mut self, _p: &Self::Protocol, io: &mut T, req: Self::Request) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let data = serde_json::to_vec(&req).map_err(invalid)?;
        if data.len() > MAX_REQUEST_SIZE {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "swarm request over its size cap"));
        }
        write_framed(io, &data).await
    }

    async fn write_response<T>(&mut self, _p: &Self::Protocol, io: &mut T, res: Self::Response) -> io::Result<()>
    where
        T: AsyncWrite + Unpin + Send,
    {
        let data = serde_json::to_vec(&res).map_err(invalid)?;
        if data.len() > MAX_REPLY_SIZE {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "swarm reply over its size cap"));
        }
        write_framed(io, &data).await
    }
}

/// The behaviour: every node answers (`Get` from what it holds, `Enroll` when it owns a swarm) and
/// asks; a bootstrap keeps and shares blobs.
pub fn swarm_behaviour(support: ProtocolSupport) -> request_response::Behaviour<SwarmCodec> {
    let config = request_response::Config::default()
        .with_request_timeout(std::time::Duration::from_secs(10))
        .with_max_concurrent_streams(MAX_STREAMS);
    request_response::Behaviour::new([(SWARM_PROTOCOL, support)], config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::swarm_blob::{generate_swarm_secret, seal_blob, swarm_keys, KIND_ADVERT, MAX_BLOB_BYTES};

    fn big_blob() -> SealedBlob {
        let who = libp2p::identity::Keypair::generate_ed25519().public().to_peer_id();
        seal_blob(&swarm_keys(&generate_swarm_secret(), 1, &"ab".repeat(32)), KIND_ADVERT, &who, 1, &vec![9u8; MAX_BLOB_BYTES]).unwrap()
    }

    #[tokio::test]
    async fn a_put_of_the_largest_blob_fits_and_a_bigger_frame_is_refused_unread() {
        let req = SwarmRequest::Put { blob: big_blob() };
        let mut buf = Vec::new();
        SwarmCodec.write_request(&SWARM_PROTOCOL, &mut buf, req.clone()).await.unwrap();
        assert!(buf.len() < MAX_REQUEST_SIZE);
        let got = SwarmCodec.read_request(&SWARM_PROTOCOL, &mut futures::io::Cursor::new(buf)).await.unwrap();
        assert_eq!(got, req);
        let mut wire = ((MAX_REQUEST_SIZE + 1) as u32).to_be_bytes().to_vec();
        wire.extend(vec![b'{'; 64]);
        assert!(SwarmCodec.read_request(&SWARM_PROTOCOL, &mut futures::io::Cursor::new(wire)).await.is_err());
    }

    #[tokio::test]
    async fn a_full_answer_fits_the_reply_cap() {
        let mut store = crate::swarm_store::SwarmStore::default();
        let secret = generate_swarm_secret();
        let keys = swarm_keys(&secret, 1, &"ab".repeat(32));
        for _ in 0..80 {
            let who = libp2p::identity::Keypair::generate_ed25519().public().to_peer_id();
            let b = seal_blob(&keys, KIND_ADVERT, &who, 1_750_000_000_000, &vec![9u8; MAX_BLOB_BYTES]).unwrap();
            store.put(b, &who.to_string(), "n", true, 1_750_000_000_000).unwrap_or_else(|_| ());
        }
        let (blobs, next) = store.get(&[keys.tag.clone()], &[], None, 1_750_000_000_000);
        let reply = SwarmReply { blobs, next, ..Default::default() };
        let mut buf = Vec::new();
        SwarmCodec.write_response(&SWARM_PROTOCOL, &mut buf, reply.clone()).await.unwrap();
        let got = SwarmCodec.read_response(&SWARM_PROTOCOL, &mut futures::io::Cursor::new(buf)).await.unwrap();
        assert_eq!(got, reply);
    }

    #[test]
    fn requests_and_replies_read_as_written() {
        let get = SwarmRequest::Get { tags: vec!["ab".repeat(16)], uploaders: vec![], after: None };
        let s = serde_json::to_string(&get).unwrap();
        assert_eq!(s, format!(r#"{{"op":"get","tags":["{}"]}}"#, "ab".repeat(16)));
        assert_eq!(serde_json::from_str::<SwarmRequest>(&s).unwrap(), get);
        // A minimal reply is just its status; a refusal says why and when.
        assert_eq!(serde_json::to_string(&SwarmReply::ok()).unwrap(), r#"{"status":"ok"}"#);
        let r: SwarmReply = serde_json::from_str(r#"{"status":"refused","message":"rate","retry_after_s":5}"#).unwrap();
        assert_eq!(r, SwarmReply::later("rate", 5));
    }
}
