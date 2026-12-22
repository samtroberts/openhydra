// Copyright 2021 Protocol Labs.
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

use libp2p_swarm::StreamProtocol;

pub(crate) mod inbound;
pub(crate) mod outbound;
pub const PROTOCOL_NAME: StreamProtocol = StreamProtocol::new("/libp2p/dcutr");

const MAX_MESSAGE_SIZE_BYTES: usize = 4096;

/// OpenHydra patch (20 Dec 2026, work item A): an in-memory stream pair, so the tests can run a
/// handshake against a scripted peer.
#[cfg(test)]
pub(crate) mod test_pipe {
    use futures::channel::mpsc;
    use futures::{AsyncRead, AsyncWrite, StreamExt};
    use std::io;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    pub(crate) struct Pipe {
        rx: mpsc::UnboundedReceiver<Vec<u8>>,
        tx: mpsc::UnboundedSender<Vec<u8>>,
        buf: Vec<u8>,
    }

    pub(crate) fn pair() -> (Pipe, Pipe) {
        let (a_tx, b_rx) = mpsc::unbounded();
        let (b_tx, a_rx) = mpsc::unbounded();
        (Pipe { rx: a_rx, tx: a_tx, buf: Vec::new() }, Pipe { rx: b_rx, tx: b_tx, buf: Vec::new() })
    }

    impl AsyncRead for Pipe {
        fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, out: &mut [u8]) -> Poll<io::Result<usize>> {
            if self.buf.is_empty() {
                match self.rx.poll_next_unpin(cx) {
                    Poll::Ready(Some(v)) => self.buf = v,
                    Poll::Ready(None) => return Poll::Ready(Ok(0)),
                    Poll::Pending => return Poll::Pending,
                }
            }
            let n = out.len().min(self.buf.len());
            out[..n].copy_from_slice(&self.buf[..n]);
            self.buf.drain(..n);
            Poll::Ready(Ok(n))
        }
    }

    impl AsyncWrite for Pipe {
        fn poll_write(self: Pin<&mut Self>, _: &mut Context<'_>, b: &[u8]) -> Poll<io::Result<usize>> {
            match self.tx.unbounded_send(b.to_vec()) {
                Ok(()) => Poll::Ready(Ok(b.len())),
                Err(_) => Poll::Ready(Err(io::ErrorKind::BrokenPipe.into())),
            }
        }
        fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
        fn poll_close(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            self.tx.close_channel();
            Poll::Ready(Ok(()))
        }
    }
}
