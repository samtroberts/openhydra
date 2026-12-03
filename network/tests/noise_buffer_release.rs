// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The patched libp2p-noise (network/patched-deps/libp2p-noise) releases a session's buffers over
//! 16 KiB once they are empty again, where upstream kept each at the largest frame carried (up to
//! 64 KiB each, ~200 KiB a connection: ~135 MB of a bootstrap's heap at 2,500 connections, profile
//! 30 Nov). These run real noise sessions over libp2p's in-memory transport: every buffer ends at or
//! under the threshold after small and large transfers both ways, and data arrives intact through
//! hundreds of messages of random sizes (the release must never lose or reorder a byte).
//!
//! Run:  cargo test -p openhydra-network --test noise_buffer_release

use futures::prelude::*;
use libp2p::core::transport::{MemoryTransport, Transport};
use libp2p::core::upgrade::{InboundConnectionUpgrade, OutboundConnectionUpgrade};
use libp2p::identity::Keypair;
use libp2p::noise;
use rand::{Rng, SeedableRng};

type Session = noise::Output<libp2p::core::transport::memory::Channel<Vec<u8>>>;

/// A noise session pair over the in-memory transport.
async fn pair() -> (Session, Session) {
    let port = rand::random::<u64>().max(1);
    let mut t = MemoryTransport::default();
    t.listen_on(libp2p::core::transport::ListenerId::next(), format!("/memory/{port}").parse().unwrap()).unwrap();
    let dial = MemoryTransport::default()
        .dial(format!("/memory/{port}").parse().unwrap(), libp2p::core::transport::DialOpts { role: libp2p::core::Endpoint::Dialer, port_use: libp2p::core::transport::PortUse::New })
        .unwrap();
    let accept = async {
        loop {
            if let libp2p::core::transport::TransportEvent::Incoming { upgrade, .. } = futures::future::poll_fn(|cx| std::pin::Pin::new(&mut t).poll(cx)).await {
                return upgrade.await.unwrap();
            }
        }
    };
    let (a, b) = futures::join!(dial, accept);
    let (ka, kb) = (Keypair::generate_ed25519(), Keypair::generate_ed25519());
    let (ra, rb) = futures::join!(
        noise::Config::new(&ka).unwrap().upgrade_outbound(a.unwrap(), "/noise"),
        noise::Config::new(&kb).unwrap().upgrade_inbound(b, "/noise"),
    );
    (ra.unwrap().1, rb.unwrap().1)
}

fn all_within(caps: [usize; 4]) -> bool {
    caps.iter().all(|c| *c <= noise::OPENHYDRA_KEEP_BYTES)
}

/// `from` sends `data` and flushes while `to` reads exactly that much (10 s at most: a byte lost
/// would otherwise leave the read waiting forever).
async fn send(from: &mut Session, to: &mut Session, data: &[u8]) -> Vec<u8> {
    let mut got = vec![0u8; data.len()];
    let both = async { futures::join!(async { from.write_all(data).await?; from.flush().await }, to.read_exact(&mut got)) };
    let (w, r) = tokio::time::timeout(std::time::Duration::from_secs(10), both).await.expect("the transfer stalled: bytes lost?");
    w.unwrap();
    r.unwrap();
    got
}

#[tokio::test]
async fn buffers_go_back_under_the_threshold_after_big_frames_both_ways() {
    let (mut a, mut b) = pair().await;
    // Small messages never grow anything past it.
    let small = vec![1u8; 300];
    assert_eq!(send(&mut a, &mut b, &small).await, small);
    assert!(all_within(a.openhydra_buffer_capacities()), "{:?}", a.openhydra_buffer_capacities());
    assert!(all_within(b.openhydra_buffer_capacities()), "{:?}", b.openhydra_buffer_capacities());

    // 200 KB (several full 64 KiB frames) one way, then the other: both ends release afterwards.
    let big: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
    assert_eq!(send(&mut a, &mut b, &big).await, big);
    assert!(all_within(a.openhydra_buffer_capacities()), "sender after a big write: {:?}", a.openhydra_buffer_capacities());
    assert!(all_within(b.openhydra_buffer_capacities()), "receiver after a big read: {:?}", b.openhydra_buffer_capacities());
    assert_eq!(send(&mut b, &mut a, &big).await, big);
    assert!(all_within(a.openhydra_buffer_capacities()), "{:?}", a.openhydra_buffer_capacities());
    assert!(all_within(b.openhydra_buffer_capacities()), "{:?}", b.openhydra_buffer_capacities());

    // A frame just over the threshold (one frame, not a full 64 KiB one).
    let mid = vec![9u8; noise::OPENHYDRA_KEEP_BYTES + 100];
    assert_eq!(send(&mut a, &mut b, &mid).await, mid);
    assert!(all_within(a.openhydra_buffer_capacities()), "{:?}", a.openhydra_buffer_capacities());
    assert!(all_within(b.openhydra_buffer_capacities()), "{:?}", b.openhydra_buffer_capacities());
}

#[tokio::test]
async fn data_arrives_intact_through_hundreds_of_random_sizes_both_ways() {
    let (mut a, mut b) = pair().await;
    let mut rng = rand::rngs::StdRng::seed_from_u64(30_11_2026);
    for i in 0..400 {
        let len = match rng.gen_range(0..4) {
            0 => rng.gen_range(1..64),
            1 => rng.gen_range(64..16_000),
            2 => rng.gen_range(16_000..70_000),
            _ => rng.gen_range(70_000..150_000),
        };
        let data: Vec<u8> = (0..len).map(|_| rng.gen()).collect();
        let got = if i % 2 == 0 { send(&mut a, &mut b, &data).await } else { send(&mut b, &mut a, &data).await };
        assert!(got == data, "message {i} ({len} bytes) arrived changed");
    }
    let (ca, cb) = (a.openhydra_buffer_capacities(), b.openhydra_buffer_capacities());
    assert!(all_within(ca) && all_within(cb), "after the run: a {ca:?}, b {cb:?}");
}

#[tokio::test]
async fn a_big_frame_read_with_the_next_frame_already_in_is_released_after_that_one() {
    // One write of a full 64 KiB frame and a small one, flushed together: the receiver's framing
    // holds the small frame's bytes when it finishes the big one, so it can't release then; it must
    // after the small frame, though that one is small.
    let (mut a, mut b) = pair().await;
    for round in 0..5 {
        let data: Vec<u8> = (0..(65_519 + 5_000)).map(|i: usize| (i * 7 + round) as u8).collect();
        assert_eq!(send(&mut a, &mut b, &data).await, data);
        assert!(all_within(b.openhydra_buffer_capacities()), "round {round}: receiver {:?}", b.openhydra_buffer_capacities());
        assert!(all_within(a.openhydra_buffer_capacities()), "round {round}: sender {:?}", a.openhydra_buffer_capacities());
    }
}

#[tokio::test]
async fn yamux_sized_frames_arrive_intact_and_leave_no_big_buffer() {
    // yamux sends 16 KiB frames and flushes after each (adversarial review 30 Nov): each one is
    // over the threshold, so the buffers are released after it and come back for the next.
    let (mut a, mut b) = pair().await;
    let frame: Vec<u8> = (0..16_396u32).map(|i| (i % 253) as u8).collect();
    for i in 0..60 {
        assert_eq!(send(&mut a, &mut b, &frame).await, frame, "frame {i}");
    }
    assert!(all_within(a.openhydra_buffer_capacities()), "{:?}", a.openhydra_buffer_capacities());
    assert!(all_within(b.openhydra_buffer_capacities()), "{:?}", b.openhydra_buffer_capacities());
}

#[tokio::test]
async fn small_writes_that_double_a_buffer_past_the_threshold_are_released_too() {
    // 6 + 6 + 1 KiB written before one flush: the send buffer doubles 6 -> 12 -> 24 KiB for a 13 KiB
    // frame, under the big-frame size (adversarial review 30 Nov: left at 24 KiB for good).
    let (mut a, mut b) = pair().await;
    for round in 0..5u8 {
        let parts = [vec![round; 6 * 1024], vec![round; 6 * 1024], vec![round; 1024]];
        let mut got = vec![0u8; 13 * 1024];
        let write = async {
            for p in &parts {
                a.write_all(p).await?;
            }
            a.flush().await
        };
        let (w, r) = futures::join!(write, b.read_exact(&mut got));
        w.unwrap();
        r.unwrap();
        assert!(got.iter().all(|x| *x == round));
        assert!(all_within(a.openhydra_buffer_capacities()), "round {round}: sender {:?}", a.openhydra_buffer_capacities());
    }
}

#[tokio::test]
async fn a_read_while_this_side_has_unsent_data_keeps_both_intact() {
    // a has written but not flushed (its send buffer holds data) when a big frame from b arrives and
    // is read out: the read-side release must leave a's unsent data alone.
    let (mut a, mut b) = pair().await;
    let pending: Vec<u8> = (0..5_000u32).map(|i| (i % 241) as u8).collect();
    a.write_all(&pending).await.unwrap(); // buffered, not flushed
    let big: Vec<u8> = (0..70_000u32).map(|i| (i % 239) as u8).collect();
    assert_eq!(send(&mut b, &mut a, &big).await, big, "the big frame from b");
    let mut got = vec![0u8; pending.len()];
    let (f, r) = futures::join!(a.flush(), b.read_exact(&mut got));
    f.unwrap();
    r.unwrap();
    assert_eq!(got, pending, "a's unsent data, sent after the release, is intact");
}

/// What the release costs a bulk transfer in yamux-sized frames: the same transfer with the release
/// on and off (run with --release --ignored; prints the ratio).
#[tokio::test]
#[ignore]
async fn bulk_transfer_cost() {
    use std::sync::atomic::Ordering::Relaxed;
    let frame: Vec<u8> = vec![7; 16_396];
    let mb = 256;
    let n = mb * 1024 * 1024 / frame.len();
    let mut secs = Vec::new();
    for enabled in [false, true, false, true] {
        noise::OPENHYDRA_RELEASE_ENABLED.store(enabled, Relaxed);
        let (mut a, mut b) = pair().await;
        let before = noise::OPENHYDRA_RELEASES.load(Relaxed);
        let t = std::time::Instant::now();
        for _ in 0..n {
            send(&mut a, &mut b, &frame).await;
        }
        let s = t.elapsed().as_secs_f64();
        eprintln!("COST release={enabled}: {mb} MB in {s:.2} s ({:.0} MB/s), releases {}", mb as f64 / s, noise::OPENHYDRA_RELEASES.load(Relaxed) - before);
        secs.push((enabled, s));
    }
    noise::OPENHYDRA_RELEASE_ENABLED.store(true, Relaxed);
    let off: f64 = secs.iter().filter(|x| !x.0).map(|x| x.1).sum();
    let on: f64 = secs.iter().filter(|x| x.0).map(|x| x.1).sum();
    eprintln!("COST: the release adds {:.1}% to the transfer time", 100.0 * (on - off) / off);
}
