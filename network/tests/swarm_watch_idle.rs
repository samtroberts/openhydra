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

//! Fix plan G (Sam, 2 Dec 2026): an idle gateway reads its swarms at each catalogue pull (the light
//! touch) and is never woken by it; a request for a swarm model whose list is stale reads it at once,
//! waking the node.

mod phase3_common;

use std::time::{Duration, Instant};

use openhydra_network::swarm_blob::{generate_swarm_secret, seal_blob, swarm_keys, KIND_ADVERT};
use phase3_common::*;

#[test]
fn an_idle_gateway_reads_its_swarms_at_each_pull_without_waking() {
    openhydra_network::on_demand::override_idle_after_for_tests(Duration::from_secs(3));
    let dir = tempfile::tempdir().unwrap();
    let (_boots, ids, ports) = bootstraps(dir.path(), 1, |_| Vec::new());
    let boot = vec![addr(ports[0], ids[0])];
    // A member that serves (held connection) leaves a blob under the swarm's tag.
    let member = node_with(dir.path(), "member", boot.clone(), true, openhydra_network::on_demand::ConsumerConnection::Held);
    let keys = swarm_keys(&generate_swarm_secret(), 1, &"ab".repeat(32));
    let peer: libp2p::PeerId = member.libp2p_peer_id().parse().unwrap();
    let blob = seal_blob(&keys, KIND_ADVERT, &peer, now_ms(), b"an advert").unwrap();
    wait_for(40, "the blob kept", || member.swarm_client().put(blob.clone()).ok(), |v| v.as_deref() == Some("ok"));

    // The gateway: reads the list once, goes idle.
    let gw = node_with(dir.path(), "gateway", boot, false, openhydra_network::on_demand::ConsumerConnection::OnDemand);
    wait_for(40, "a catalogue pulled", || {
        let _ = gw.refresh_models();
        gw.status().map(|s| s.on_demand.catalogue_supported).unwrap_or(false)
    }, |ok| *ok);
    let swarms = gw.swarm_client();
    swarms.watch(vec![keys.tag.clone()]).unwrap();
    wait_for(40, "idle", || gw.status().unwrap().on_demand.idle, |i| *i);
    assert!(swarms.watched().unwrap().is_none(), "nothing read yet");

    // A pull (as every 2 to 5 minutes; asked for here): the watched tag comes with it, and the node
    // stays idle throughout.
    let _ = gw.refresh_models();
    let got = wait_for(30, "the watched tag read at the pull", || swarms.watched().unwrap(), |w| w.is_some()).unwrap();
    assert_eq!(got.1, vec![blob.clone()]);
    let until = Instant::now() + Duration::from_secs(8);
    while Instant::now() < until {
        assert!(gw.status().unwrap().on_demand.idle, "woke for the light touch");
        std::thread::sleep(Duration::from_millis(250));
    }
    wait_for(20, "the pull's connection closed again", || gw.status().unwrap().peers.len(), |n| *n == 0);
    assert!(swarms.watched().unwrap().is_none(), "taken once");

    // A swarm model asked for, its list stale: read now, waking the node.
    let now = swarms.get_now(vec![keys.tag.clone()], Duration::from_secs(2)).unwrap();
    assert_eq!(now, vec![blob]);
    assert!(!gw.status().unwrap().on_demand.idle, "woken for it");
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64
}
