// Copyright 2019 Parity Technologies (UK) Ltd.
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
// OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.

//! Noise protocol I/O.

mod framed;
pub(crate) mod handshake;
use asynchronous_codec::Framed;
use bytes::Bytes;
use framed::{Codec, MAX_FRAME_LEN};
use futures::prelude::*;
use futures::ready;
use std::{
    cmp::min,
    fmt, io,
    pin::Pin,
    task::{Context, Poll},
};

/// OpenHydra patch (30 Nov 2026): a session's buffers over this many bytes are released once they
/// are empty again. Upstream kept each one at the largest frame it had carried (up to 64 KiB each
/// for the send buffer, the encryption buffer and the framing's read and write buffers), so every
/// connection that had once moved a big frame held ~200 KiB from then on: at 2,500 connections that
/// was ~135 MB of a bootstrap's heap (profile, 30 Nov). A release follows any frame that grew a
/// buffer past this (whatever the frame's own size: buffers grow by doubling), so traffic in small
/// frames allocates nothing extra. A bulk transfer through yamux, whose frames are 16 KiB, releases
/// after each frame and allocates its buffers again for the next (adversarial review 30 Nov): two
/// releases a frame, one each side, which added 4.8% to a transfer in memory at ~580 MB/s
/// (network/tests/noise_buffer_release.rs, `bulk_transfer_cost`, 30 Nov), where encryption is the only
/// other cost; over a network, less.
pub const OPENHYDRA_KEEP_BYTES: usize = 16 * 1024;

/// OpenHydra patch: how many times session buffers were released (tests and the cost measurement).
#[doc(hidden)]
pub static OPENHYDRA_RELEASES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// OpenHydra patch: tests may turn the release off to measure what it costs.
#[doc(hidden)]
pub static OPENHYDRA_RELEASE_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// OpenHydra patch: a frame this large or larger grows a buffer past [`OPENHYDRA_KEEP_BYTES`] (the
/// encryption buffer takes the frame plus 1 KiB, the framing adds a length and a tag), so the
/// buffers are released after it.
const BIG_FRAME: usize = OPENHYDRA_KEEP_BYTES - 2 * 1024;

/// A noise session to a remote.
///
/// `T` is the type of the underlying I/O resource.
pub struct Output<T> {
    /// OpenHydra patch: an `Option` only so the framing can be taken apart and rebuilt with its
    /// buffers released ([`Output::release_big_buffers`]); always `Some` otherwise.
    io: Option<Framed<T, Codec<snow::TransportState>>>,
    recv_buffer: Bytes,
    recv_offset: usize,
    send_buffer: Vec<u8>,
    send_offset: usize,
    /// OpenHydra patch: a frame of [`BIG_FRAME`] or more went out or came in, or a buffer grew past
    /// [`OPENHYDRA_KEEP_BYTES`], since the buffers were last released.
    big_since_release: bool,
}

impl<T> fmt::Debug for Output<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NoiseOutput").finish()
    }
}

impl<T> Output<T> {
    fn new(io: Framed<T, Codec<snow::TransportState>>) -> Self {
        Output {
            io: Some(io),
            recv_buffer: Bytes::new(),
            recv_offset: 0,
            send_buffer: Vec::new(),
            send_offset: 0,
            big_since_release: false,
        }
    }

    fn framed(&mut self) -> Pin<&mut Framed<T, Codec<snow::TransportState>>>
    where
        T: Unpin,
    {
        Pin::new(self.io.as_mut().expect("noise framing is only taken apart within release_big_buffers"))
    }

    /// OpenHydra patch: the capacities of the send buffer, the encryption buffer, and the framing's
    /// read and write buffers (tests: `network/tests/noise_buffer_release.rs`).
    #[doc(hidden)]
    pub fn openhydra_buffer_capacities(&mut self) -> [usize; 4]
    where
        T: AsyncRead + AsyncWrite,
    {
        let parts = self.io.take().expect("noise framing present").into_parts();
        let caps = [self.send_buffer.capacity(), parts.codec.encrypt_capacity(), parts.read_buffer.capacity(), parts.write_buffer.capacity()];
        self.io = Some(Framed::from_parts(parts));
        caps
    }
}

impl<T: AsyncRead + AsyncWrite + Unpin> Output<T> {
    /// OpenHydra patch: whether a buffer grew past [`OPENHYDRA_KEEP_BYTES`] (the send buffer, the
    /// encryption buffer, the framing's read buffer; the framing's write buffer grows with the frames
    /// it carries, which [`BIG_FRAME`] covers).
    fn grown(&self) -> bool {
        let keep = OPENHYDRA_KEEP_BYTES;
        self.send_buffer.capacity() > keep
            || self.io.as_ref().is_some_and(|io| io.codec().encrypt_capacity() > keep || io.read_buffer().capacity() > keep)
    }

    /// OpenHydra patch: release every buffer over [`OPENHYDRA_KEEP_BYTES`] that is empty, after a
    /// big frame went out or came in. Called with nothing pending to send (after a completed
    /// flush, or once a received frame is fully read); bytes already read but not yet decoded stay
    /// where they are (moved back with the framing's parts, never dropped).
    fn release_big_buffers(&mut self) {
        if !OPENHYDRA_RELEASE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
            self.big_since_release = false;
            return;
        }
        OPENHYDRA_RELEASES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let big = |c: usize| c > OPENHYDRA_KEEP_BYTES;
        if self.send_offset == 0 && big(self.send_buffer.capacity()) {
            self.send_buffer = Vec::new();
        }
        let Some(framed) = self.io.take() else { return };
        let mut parts = framed.into_parts();
        parts.codec.release_encrypt_buffer(OPENHYDRA_KEEP_BYTES);
        // An empty framing buffer is replaced whatever its capacity now: after a big frame it may be
        // the small tail of the big allocation, and `bytes` re-allocates such a tail at the
        // allocation's original size on its next reserve (a 2 KiB tail grew back to 124 KiB on
        // the next 6 KiB frame, test 30 Nov). An empty `BytesMut::new()` allocates nothing.
        if parts.write_buffer.is_empty() {
            parts.write_buffer = asynchronous_codec::BytesMut::new();
        }
        if parts.read_buffer.is_empty() {
            parts.read_buffer = asynchronous_codec::BytesMut::new();
        }
        // A buffer still holding bytes (the next frame already read in, say) stays for now; the
        // next frame read out or flush tries again, even when that frame is small.
        self.big_since_release = !parts.read_buffer.is_empty() || !parts.write_buffer.is_empty() || big(self.send_buffer.capacity());
        self.io = Some(Framed::from_parts(parts));
    }
}

impl<T: AsyncRead + AsyncWrite + Unpin> AsyncRead for Output<T> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<usize>> {
        loop {
            let len = self.recv_buffer.len();
            let off = self.recv_offset;
            if len > 0 {
                let n = min(len - off, buf.len());
                buf[..n].copy_from_slice(&self.recv_buffer[off..off + n]);
                tracing::trace!(copied_bytes=%(off + n), total_bytes=%len, "read: copied");
                self.recv_offset += n;
                if len == self.recv_offset {
                    tracing::trace!("read: frame consumed");
                    // Drop the existing view so `NoiseFramed` can reuse
                    // the buffer when polling for the next frame below.
                    self.recv_buffer = Bytes::new();
                    // OpenHydra patch: a big frame read out: release what it grew (nothing is
                    // pending to send unless a write is between frames, which the release keeps).
                    if self.big_since_release && self.send_offset == 0 {
                        self.release_big_buffers();
                    }
                }
                return Poll::Ready(Ok(n));
            }

            match self.framed().poll_next(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => return Poll::Ready(Ok(0)),
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Err(e)),
                Poll::Ready(Some(Ok(frame))) => {
                    if frame.len() >= BIG_FRAME || self.grown() {
                        self.big_since_release = true;
                    }
                    self.recv_buffer = frame;
                    self.recv_offset = 0;
                }
            }
        }
    }
}

impl<T: AsyncRead + AsyncWrite + Unpin> AsyncWrite for Output<T> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let this = Pin::into_inner(self);
        let mut io = Pin::new(this.io.as_mut().expect("noise framing present"));
        let frame_buf = &mut this.send_buffer;

        // The MAX_FRAME_LEN is the maximum buffer size before a frame must be sent.
        if this.send_offset == MAX_FRAME_LEN {
            tracing::trace!(bytes=%MAX_FRAME_LEN, "write: sending");
            ready!(io.as_mut().poll_ready(cx))?;
            io.as_mut().start_send(frame_buf)?;
            this.send_offset = 0;
            this.big_since_release = true;
        }

        let off = this.send_offset;
        let n = min(MAX_FRAME_LEN, off.saturating_add(buf.len()));
        this.send_buffer.resize(n, 0u8);
        let n = min(MAX_FRAME_LEN - off, buf.len());
        this.send_buffer[off..off + n].copy_from_slice(&buf[..n]);
        this.send_offset += n;
        tracing::trace!(bytes=%this.send_offset, "write: buffered");

        Poll::Ready(Ok(n))
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = Pin::into_inner(self);
        let mut io = Pin::new(this.io.as_mut().expect("noise framing present"));
        let frame_buf = &mut this.send_buffer;

        // Check if there is still one more frame to send.
        if this.send_offset > 0 {
            ready!(io.as_mut().poll_ready(cx))?;
            tracing::trace!(bytes= %this.send_offset, "flush: sending");
            if this.send_offset >= BIG_FRAME {
                this.big_since_release = true;
            }
            io.as_mut().start_send(frame_buf)?;
            this.send_offset = 0;
        }

        ready!(io.as_mut().poll_flush(cx))?;
        // OpenHydra patch: smaller frames can still grow a buffer past the threshold (doubling).
        if !this.big_since_release && this.grown() {
            this.big_since_release = true;
        }
        // OpenHydra patch: everything sent; a big frame went out since the last release.
        if this.big_since_release {
            this.release_big_buffers();
        }
        Poll::Ready(Ok(()))
    }

    fn poll_close(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        ready!(self.as_mut().poll_flush(cx))?;
        self.framed().poll_close(cx)
    }
}
