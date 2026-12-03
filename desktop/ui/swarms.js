// Swarms UI (M3): private sharing by membership credential. A swarm owner creates a group (its group
// key stays on this machine), approves members by their PUBLIC key, and hands back a signed
// credential. A member generates an enrollment request, sends it to the owner out-of-band, and pastes
// the returned credential to join. No shared secret ever leaves a machine — the whole exchange is
// public keys + signatures. Enrollment is offline copy/paste in v1 (no wire protocol).
//
// All markup is built with html`` (./html), which escapes every value — swarm/member labels are
// user-entered and untrusted (the M2 card XSS lesson). Key fingerprints are shown prominently so users can confirm
// a key out-of-band (voice/in-person) before approving — the anti-mis-enrollment control.
import { $, $$, peerShort } from "./dom";
import { html, setHTML } from "./html";
import { call } from "./bridge";
import { toast, confirmModal, failToast, isCancelled } from "./chrome";

// Default credential lifetime the owner grants (matches the agent default; surfaced so it's honest).
const CRED_TTL_SECS = 90 * 24 * 3600; // 90 days

// Fix plan A: whether this app's gateway holds a relay circuit, for the owner cards' status line.
let ownerReachable = null;

// How long ago `ms` (unix ms) was, roughly: "just now", "5 min ago", "3 h ago", "2 days ago".
function ago(ms) {
  const s = Math.max(0, (Date.now() - Number(ms)) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}

// ── main view ──
export async function renderSwarms() {
  const host = $("#v-swarms");
  if (!host) return;
  let swarms = [];
  try {
    swarms = await call("list_swarms");
  } catch (e) {
    setHTML(host, html`<div class="cardfail">Couldn't load swarms: ${String(e)}</div>`);
    return;
  }

  if (swarms.some((s) => s.role === "owner")) {
    try {
      ownerReachable = await call("swarm_reachable");
    } catch (e) {
      ownerReachable = null;
    }
  }

  const intro = html`<div class="row" style="margin-bottom:10px">
    <div class="ctitle">Swarms</div>
    <span class="mut" style="margin-left:auto;font-size:11.5px">Private sharing · no shared secret leaves your machine</span>
    </div>
    <div class="card pad" style="margin-bottom:14px">
    <div class="mut" style="font-size:12px;line-height:1.5">A <b>swarm</b> is a private group you share models with. <b>Create</b> one to become its owner and approve members by their key; <b>join</b> someone else's by sending them an enrollment request and pasting the credential they return. Everything exchanged is a public key or a signature — the group's private key never leaves the owner's machine.</div>
    <div class="row" style="gap:8px;margin-top:12px"><button class="btn brand sm" id="swcreate"><span class="icon" data-i="plus"></span>Create swarm</button><button class="btn outline sm" id="swjoin">Join a swarm</button><button class="btn ghost sm" id="swrestore" title="Bring back a swarm you own from a backup file">Restore from backup</button></div>
    </div>`;

  // Fix plan J (F29): joining and renewing need this machine's clock within 5 minutes of the owner's.
  let skew = null;
  try {
    skew = await call("clock_skew");
  } catch (e) {
    skew = null;
  }
  const skewBanner = skew && (skew.state === "warn" || skew.state === "error")
    ? html`<div class="card pad" role="status" style="margin-bottom:14px;font-size:12px;color:hsl(var(--warning))">This computer's clock is about ${Math.round(Math.abs(Number(skew.skew_ms || 0)) / 60000)} min ${Number(skew.skew_ms) > 0 ? "ahead" : "behind"}. Joining and renewing swarms need it within 5 minutes of the owner's: set the clock to update automatically.</div>`
    : "";

  const list = swarms.length
    ? swarms.map(swarmCardHtml)
    : html`<div class="card pad mut" style="font-size:12.5px">No swarms yet. Create one to share privately, or join someone else's.</div>`;

  setHTML(host, html`${intro}${skewBanner}${list}`);

  $("#swcreate", host).onclick = createSwarmModal;
  $("#swjoin", host).onclick = joinSwarmModal;
  $("#swrestore", host).onclick = restoreModal;
  wireSwarmCards(host, swarms);
}

// ── one swarm card (owner shows members + approve/revoke; member shows the credential) ──
function swarmCardHtml(s) {
  const owner = s.role === "owner";
  const roleBadge = owner
    ? html`<span class="badge ok" title="You own this swarm">owner</span>`
    : html`<span class="badge secondary" title="You're a member of this swarm">member</span>`;
  const sub = owner
    ? `${s.member_count} member${s.member_count === 1 ? "" : "s"}${s.revoked_count ? ` · ${s.revoked_count} revoked` : ""}`
    : s.credential_expires_at
      ? `credential expires ${new Date(Number(s.credential_expires_at)).toLocaleDateString()}`
      : s.control_credential_expires_at
        // A control-only device holds no serve credential: say what it does hold.
        ? `rig control · expires ${new Date(Number(s.control_credential_expires_at)).toLocaleDateString()}`
        : s.joining
          ? `joining · ${s.joining}`
          : "no credential";

  const memberRows =
    owner && s.members.length
      ? html`<table style="margin:6px 6px 8px"><tbody>${s.members.map((m) => html`<tr>
              <td><b>${m.label || "member"}</b>${m.keys && m.keys.length > 1 ? html` <span class="mut" style="font-size:10.5px" title="One device: its keys are revoked together">· ${m.keys.length} keys</span>` : ""}<div class="mut mono" style="font-size:10.5px">${m.fingerprint}</div></td>
              <td class="mut" style="font-size:11px">expires ${new Date(Number(m.expires_at)).toLocaleDateString()}</td>
              <td style="text-align:right"><button class="btn ghost sm swrevoke" data-swarm="${s.swarm_public_key}" data-member="${m.member_public_key}" data-label="${m.label || "member"}">Revoke</button></td>
              </tr>`)}</tbody></table>`
      : owner
        ? html`<div class="mut" style="font-size:11.5px;padding:2px 8px 8px">No members yet. Approve someone's enrollment request to add them.</div>`
        : "";

  // Online enrollment (2 Dec 2026): requests that came in with an invite, waiting for the owner.
  const pendingRows =
    owner && s.pending && s.pending.length
      ? html`<div class="mut" style="font-size:11px;padding:2px 16px 0">Waiting for your approval</div>
        <table style="margin:6px 6px 8px"><tbody>${s.pending.map((p) => html`<tr>
              <td><b>${p.label || "a device"}</b><div class="mut mono" style="font-size:10.5px" title="Confirm this fingerprint with them before approving">${p.fingerprint}</div></td>
              <td class="mut" style="font-size:11px">${p.role === "provide" ? "to serve the swarm" : p.role === "consume" ? "to use the swarm" : "to use and serve"}${p.keys && p.keys.length > 1 ? " · one device" : ""} · asked ${ago(p.received_at)}</td>
              <td style="text-align:right;white-space:nowrap"><button class="btn brand sm swpapprove" data-swarm="${s.swarm_public_key}" data-member="${p.member_public_key}">Approve</button>
              <button class="btn ghost sm swpdeny" data-swarm="${s.swarm_public_key}" data-member="${p.member_public_key}">Deny</button></td>
              </tr>`)}</tbody></table>`
      : "";

  const provideBadge = !owner && s.member_can_provide ? html`<span class="badge" title="This machine serves its swarm-bound private models to the swarm">serves</span>` : "";

  // Fix plan B: a member that can't read its swarm any more and can't catch up, and an owner whose
  // lists didn't all fit to send.
  const strandedBadge = !owner && s.stranded
    ? html`<span class="badge warn" title="This device fell too far behind the swarm's secret to catch up on its own. Ask the owner for a new invite and join again.">stranded: re-join</span>`
    : "";
  // Phase 3: the owner declined to renew this device (a neutral line, not "stranded").
  // Fix plan G: the owner let this device use the swarm but not serve it (or granted part of it).
  const grantRow = !owner && s.grant_note
    ? html`<div class="mut" style="font-size:11.5px;padding:2px 16px 8px" role="status">${s.grant_note}</div>`
    : "";
  const declinedRow = !owner && s.renew_declined
    ? html`<div class="mut" style="font-size:11.5px;padding:2px 16px 8px" role="status">The owner didn't renew this device: ${s.renew_declined}. It asks again every hour.</div>`
    : "";
  // Fix plan A: can members reach this app (to join and renew)?
  const active = owner && (s.member_count > 0 || (s.pending && s.pending.length));
  const reachRow = active && ownerReachable !== null
    ? html`<div class="mut" style="font-size:11.5px;padding:2px 16px 8px" role="status">${ownerReachable ? "Reachable from outside, through a relay." : "Not reachable from outside right now: members can't join or renew until it is (this app keeps trying)."}</div>`
    : "";
  // Fix plan D: the names the swarm routes, and names members propose (add or ignore).
  const catalogueRow = owner && s.catalogue && s.catalogue.length
    ? html`<div class="mut" style="font-size:11px;padding:2px 16px 4px">Models this swarm routes: ${s.catalogue.map((e) => html`<span class="badge" style="margin-right:4px">${e.name} <button class="btn ghost sm swcatrm" data-swarm="${s.swarm_public_key}" data-name="${e.name}" title="Stop routing this name in the swarm">×</button></span>`)}</div>`
    : "";
  const proposedRows = owner && s.proposed_models && s.proposed_models.length
    ? html`<div class="mut" style="font-size:11px;padding:2px 16px 0">Members offer models this swarm doesn't route yet</div>
      <table style="margin:6px 6px 8px"><tbody>${s.proposed_models.map((n) => html`<tr><td><b>${n}</b></td>
        <td style="text-align:right"><button class="btn brand sm swcatadd" data-swarm="${s.swarm_public_key}" data-name="${n}">Add</button>
        <button class="btn ghost sm swcatignore" data-swarm="${s.swarm_public_key}" data-name="${n}">Ignore</button></td></tr>`)}</tbody></table>`
    : "";
  // Fix plan F (O2): members from before v2 need to update OpenHydra and join again.
  const updateRows = owner && s.needs_update && s.needs_update.length
    ? html`<div class="mut" style="font-size:11px;padding:2px 16px 0">Needs update: these members joined with an older OpenHydra and must update, then join again</div>
      <table style="margin:6px 6px 8px"><tbody>${s.needs_update.map((m) => html`<tr><td><b>${m.label || "member"}</b> <span class="badge warn">needs update</span></td>
        <td style="text-align:right"><button class="btn outline sm swreinvite" data-swarm="${s.swarm_public_key}" data-label="${s.label}" title="Make an invite link to send them">Invite again</button></td></tr>`)}</tbody></table>`
    : "";
  // Fix plan I (D5): backups: stale after a rotation; a restore under way signs nothing yet.
  const backupRow = owner
    ? s.restoring
      ? html`<div class="mut" role="status" style="font-size:11.5px;padding:2px 16px 8px">Restoring: catching up with the swarm before signing anything (a minute or two, online)${s.restore_heard ? ` — ${s.restore_heard.bootstraps} of 2 bootstraps answered so far${s.restore_heard.members ? `, and ${s.restore_heard.members} member${s.restore_heard.members === 1 ? "" : "s"}` : ""}` : ""}.</div>`
      : s.backup_stale
        ? html`<div class="mut" role="status" style="font-size:11.5px;padding:2px 16px 8px;color:hsl(var(--warning))">Your backup is out of date (the swarm's keys changed since): make a new one.</div>`
        : ""
    : "";
  const problemRow = owner && s.publish_problem
    ? html`<div class="mut" style="font-size:11.5px;padding:2px 16px 8px;color:hsl(var(--warning))" role="status">⚠ ${s.publish_problem}</div>`
    : "";

  const actions = owner
    ? html`<button class="btn outline sm swinvite" data-swarm="${s.swarm_public_key}" data-label="${s.label}" title="A link someone joins with; their request comes to this app">Invite</button>
      <button class="btn brand sm swaddmember" data-swarm="${s.swarm_public_key}" data-label="${s.label}">Add member</button>
      <button class="btn ghost sm swbackup" data-swarm="${s.swarm_public_key}" data-label="${s.label}" title="Save this swarm's keys to a file sealed with a passphrase">Back up</button>
      <button class="btn ghost sm swrotateloc" data-swarm="${s.swarm_public_key}" title="Seal where this app says it is under a new key: links made before stop finding it (their addresses still work); members get the new key on their own">New locator key</button>`
    : s.joining
      ? html`<button class="btn outline sm swretry" data-swarm="${s.swarm_public_key}" title="Ask the owner's node again now">Try now</button>`
    : s.member_can_control
      ? html`<button class="btn brand sm swremote" data-swarm="${s.swarm_public_key}" data-label="${s.label}" title="Flip one of this rig's models between Private and Global from here">Control rig</button>`
      : "";

  return html`<div class="card" style="margin-bottom:14px">
    <div class="row" style="padding:14px 16px 8px;gap:8px">
    <div><div class="ctitle" style="display:flex;align-items:center;gap:8px">${s.label || "Swarm"} ${roleBadge} ${provideBadge} ${strandedBadge}</div>
    <div class="mut mono" style="font-size:10.5px;margin-top:3px" title="Group key fingerprint — confirm this out-of-band">${s.fingerprint}</div></div>
    <div class="grow"></div>
    <span class="mut" style="font-size:11.5px">${sub}</span>
    ${actions}
    <button class="btn ghost sm swforget" data-swarm="${s.swarm_public_key}" data-label="${s.label || "this swarm"}" data-owner="${owner ? "1" : "0"}" title="${owner ? "Delete this swarm and its group key" : "Leave this swarm"}">${owner ? "Delete" : "Leave"}</button>
    </div>
    ${reachRow}
    ${backupRow}
    ${updateRows}
    ${catalogueRow}
    ${proposedRows}
    ${problemRow}
    ${grantRow}
    ${declinedRow}
    ${pendingRows}
    ${memberRows}
    </div>`;
}

function wireSwarmCards(host, swarms) {
  $$(".swinvite", host).forEach((b) => {
    b.onclick = () => inviteModal(b.dataset.swarm, b.dataset.label);
  });
  $$(".swpapprove", host).forEach((b) => {
    b.onclick = async () => {
      try {
        await call("swarm_approve_pending", { swarmPublicKey: b.dataset.swarm, memberPublicKey: b.dataset.member, grant: null });
        toast("Approved — their app picks it up within a few seconds");
        renderSwarms();
      } catch (e) {
        failToast("Approve failed", e);
      }
    };
  });
  const catalogue = (b, change, msg) => async () => {
    try {
      await call("swarm_catalogue_change", { swarmPublicKey: b.dataset.swarm, add: [], remove: [], ignore: [], ...change });
      toast(msg);
      renderSwarms();
    } catch (e) {
      failToast("Failed", e);
    }
  };
  $$(".swcatadd", host).forEach((b) => (b.onclick = catalogue(b, { add: [b.dataset.name] }, "Added: members get it within minutes")));
  $$(".swcatignore", host).forEach((b) => (b.onclick = catalogue(b, { ignore: [b.dataset.name] }, "Ignored")));
  $$(".swcatrm", host).forEach((b) => (b.onclick = catalogue(b, { remove: [b.dataset.name] }, "Removed: no longer routed in the swarm")));
  $$(".swbackup", host).forEach((b) => (b.onclick = () => backupModal(b.dataset.swarm, b.dataset.label)));
  $$(".swreinvite", host).forEach((b) => (b.onclick = () => inviteModal(b.dataset.swarm, b.dataset.label)));
  $$(".swrotateloc", host).forEach((b) => {
    b.onclick = async () => {
      const ok = await confirmModal("New locator key?", "Invite links made before stop finding this app (their addresses still work). Members get the new key on their own.", "Use a new key");
      if (!ok) return;
      try {
        await call("swarm_rotate_locator", { swarmPublicKey: b.dataset.swarm });
        toast("New locator key: members get it within a few minutes");
      } catch (e) {
        failToast("Failed", e);
      }
    };
  });
  $$(".swretry", host).forEach((b) => {
    b.onclick = async () => {
      try {
        await call("swarm_retry_now", { swarmPublicKey: b.dataset.swarm });
        toast("Asking the owner again");
      } catch (e) {
        failToast("Failed", e);
      }
    };
  });
  $$(".swpdeny", host).forEach((b) => {
    b.onclick = async () => {
      try {
        await call("swarm_deny_pending", { swarmPublicKey: b.dataset.swarm, memberPublicKey: b.dataset.member });
        toast("Request turned down");
        renderSwarms();
      } catch (e) {
        failToast("Failed", e);
      }
    };
  });
  $$(".swaddmember", host).forEach((b) => {
    b.onclick = () => approveMemberModal(b.dataset.swarm, b.dataset.label);
  });
  $$(".swremote", host).forEach((b) => {
    b.onclick = () => remoteScopeModal(b.dataset.swarm, b.dataset.label);
  });
  $$(".swrevoke", host).forEach((b) => {
    b.onclick = async () => {
      if (!(await confirmModal(`Revoke "${b.dataset.label}"?`, "They lose access immediately and can't be re-approved without un-revoking.", "Revoke"))) return;
      try {
        await call("swarm_revoke_member", { swarmPublicKey: b.dataset.swarm, memberPublicKey: b.dataset.member });
        toast("Member revoked");
        renderSwarms();
      } catch (e) {
        toast(`Revoke failed: ${e}`);
      }
    };
  });
  $$(".swforget", host).forEach((b) => {
    b.onclick = async () => {
      // The app confirms this in a native dialog (it destroys a key or drops a credential).
      const owner = b.dataset.owner === "1";
      try {
        await call("forget_swarm", { swarmPublicKey: b.dataset.swarm });
        toast(owner ? "Swarm deleted" : "Left swarm");
        renderSwarms();
      } catch (e) {
        failToast("Failed", e);
      }
    };
  });
}

// ── online invite (owner) ──
function inviteModal(swarmPublicKey, swarmLabel) {
  const { back, close } = modal(
    `Invite to “${swarmLabel || "this swarm"}”`,
    html`<div class="cmodal-path">Send this link to the person joining. Their app sends a request to yours, which shows up here to approve. It works while this app is open, and for 7 days.</div>
      <label class="mut" style="font-size:11px;margin-top:10px;display:block">What members joining with it may do</label>
      ${segmented("grant", [
        { v: "member", label: "Use and serve", title: "Use the swarm's models and serve their own to it (default)" },
        { v: "consume", label: "Use only", title: "Use the swarm's models; serve nothing to it" },
      ], "member")}
      <label class="row" style="gap:8px;margin-top:10px;font-size:12px"><input type="checkbox" class="swauto"/> Let the first person who uses this link in without asking me</label>
      <label class="row" style="gap:8px;margin-top:6px;font-size:12px" title="Off: the link names only addresses that work from anywhere"><input type="checkbox" class="swlan"/> Also name this network's local addresses (for someone on the same Wi-Fi)</label>
      <div class="mut swreach" role="status" style="font-size:11.5px;margin-top:10px">Checking whether others can reach this app…</div>
      <div class="row" style="margin-top:10px"><button class="btn brand sm swmkinvite" disabled>Make the link</button></div>
      <div class="swinvout"></div>`,
    html`<button class="btn ghost sm swcancel">Close</button>`,
  );
  let grant = "member";
  wireSegmented(back, "grant", (v) => (grant = v));
  // Fix plan A: the link is made once this app holds a relay circuit (reachable from any network).
  // Without a relay yet, a link naming this network's local addresses still works on this network.
  let timer = null;
  let ready = false;
  const show = () => {
    const lan = $(".swlan", back).checked;
    $(".swreach", back).textContent = ready
      ? "Reachable from outside, through a relay."
      : lan
        ? "Not reachable from outside yet: a link made now works only for someone on this network."
        : "Not reachable from outside yet: getting a relay slot (a few seconds)…";
    $(".swmkinvite", back).disabled = !(ready || lan);
  };
  const check = async () => {
    if (!document.body.contains(back)) return clearInterval(timer);
    try {
      ready = await call("swarm_invite_ready", { swarmPublicKey });
    } catch (e) {
      ready = false;
    }
    show();
    if (ready) clearInterval(timer);
  };
  $(".swlan", back).onchange = show;
  check();
  timer = setInterval(check, 2000);
  $(".swcancel", back).onclick = () => {
    clearInterval(timer);
    close();
  };
  $(".swmkinvite", back).onclick = async () => {
    try {
      const magnet = await call("swarm_create_invite", { swarmPublicKey, autoApprove: $(".swauto", back).checked, grant, ttlHours: 168, includeLan: $(".swlan", back).checked });
      setHTML($(".swinvout", back), credBox("Invite link", magnet, "Anyone holding it can ask to join; with the box above ticked, the first one is let in at once (anyone after waits for you).", 0));
      $(".swcopy0", back).onclick = copyBtnRow(magnet, "Invite copied");
    } catch (e) {
      failToast("Couldn't make the invite", e);
    }
  };
}

// Fix plan I (D5): back a swarm up with a passphrase (twice), saved where the user picks.
function backupModal(swarmPublicKey, swarmLabel) {
  const { back, close } = modal(
    `Back up “${swarmLabel || "this swarm"}”`,
    html`<div class="cmodal-path">The backup holds this swarm's keys, sealed with a passphrase. Anyone with both can run your swarm, so keep them apart. <b>A lost passphrase can't be recovered.</b></div>
      <input class="input swpass1" type="password" placeholder="Passphrase (12 characters or more; a few unrelated words)" style="width:100%;margin-top:10px"/>
      <input class="input swpass2" type="password" placeholder="The passphrase again" style="width:100%;margin-top:6px"/>
      <div class="row" style="margin-top:10px"><button class="btn brand sm swdobackup">Save backup…</button></div>`,
    html`<button class="btn ghost sm swcancel">Close</button>`,
  );
  $(".swcancel", back).onclick = close;
  $(".swdobackup", back).onclick = async () => {
    const p1 = $(".swpass1", back).value, p2 = $(".swpass2", back).value;
    if (p1 !== p2) return toast("The two passphrases differ");
    try {
      const path = await call("swarm_backup_export", { swarmPublicKey, passphrase: p1 });
      if (path) {
        toast(`Backup saved: ${path}`);
        close();
        renderSwarms();
      }
    } catch (e) {
      failToast("Couldn't back up", e);
    }
  };
}

// Fix plan I (D5): restore a swarm this machine is to own, from a backup.
function restoreModal() {
  const { back, close } = modal(
    "Restore a swarm from a backup",
    html`<div class="cmodal-path">Is this a new machine, with the old one still yours, or is the old machine lost?</div>
      <label class="row" style="gap:8px;margin-top:10px;font-size:12px"><input type="radio" name="swmachine" value="new" checked/> A new machine (the old one is still mine)</label>
      <label class="row" style="gap:8px;margin-top:6px;font-size:12px"><input type="radio" name="swmachine" value="lost"/> The old machine is lost or stolen: cut it off (its keys are revoked and the swarm's root replaced)</label>
      <input class="input swrpass" type="password" placeholder="The backup's passphrase" style="width:100%;margin-top:10px"/>
      <div class="row" style="margin-top:10px"><button class="btn brand sm swdorestore">Choose the backup file…</button></div>`,
    html`<button class="btn ghost sm swcancel">Close</button>`,
  );
  $(".swcancel", back).onclick = close;
  $(".swdorestore", back).onclick = async () => {
    const lost = back.querySelector('input[name="swmachine"]:checked')?.value === "lost";
    try {
      const v = await call("swarm_backup_import", { passphrase: $(".swrpass", back).value, lostMachine: lost });
      if (v) {
        toast("Restored: catching up with the swarm before signing anything");
        close();
        renderSwarms();
      }
    } catch (e) {
      failToast("Couldn't restore", e);
    }
  };
}

// ── modal scaffold (mirrors cards.js exportCardModal). `body` and `foot` are html`` markup. ──
function modal(title, body, foot, maxWidth = 560) {
  const back = document.createElement("div");
  back.className = "cmodal-back";
  setHTML(back, html`<div class="cmodal" style="max-width:${maxWidth}px"><div class="cmodal-h"><b>${title}</b></div><div class="cmodal-b">${body}</div><div class="cmodal-f">${foot}</div></div>`);
  document.body.appendChild(back);
  const close = () => back.remove();
  back.onclick = (e) => {
    if (e.target === back) close();
  };
  return { back, close };
}

function copyBtnRow(text, okMsg) {
  return () => {
    navigator.clipboard?.writeText(text);
    toast(okMsg);
  };
}

// A small segmented (single-choice) control. `options` = [{v,label,title}]; `selected` is the default
// value. Wire the change with `wireSegmented`. Used for the three-way Consume/Control/Both grant + the
// member's request role (M5 dedicated control identity).
function segmented(name, options, selected) {
  return html`<div class="row" data-seg="${name}" role="group" style="gap:6px;margin-top:6px">${options.map((o) => html`<button type="button" class="btn ${o.v === selected ? "brand" : "outline"} sm segbtn" data-seg-val="${o.v}" title="${o.title || ""}">${o.label}</button>`)}</div>`;
}

function wireSegmented(root, name, onChange) {
  const wrap = root.querySelector(`[data-seg="${name}"]`);
  if (!wrap) return;
  wrap.querySelectorAll(".segbtn").forEach((b) => {
    b.onclick = () => {
      wrap.querySelectorAll(".segbtn").forEach((x) => x.classList.replace("brand", "outline"));
      b.classList.replace("outline", "brand");
      onChange(b.dataset.segVal);
    };
  });
}

// A read-only credential/request box with a copy button. `idx` makes the copy button class unique so
// several boxes can coexist in one modal (a "Both" grant returns two credentials).
function credBox(title, magnet, note, idx) {
  return html`<div style="margin-top:12px">
    <div style="font-size:11.5px"><b>${title}</b></div>
    <div class="mut" style="font-size:11px;margin:2px 0 4px">${note}</div>
    <textarea class="input mono" rows="3" readonly style="width:100%;font-size:10.5px">${magnet}</textarea>
    <div class="row" style="margin-top:4px"><button class="btn sm brand swcopy${idx}">Copy</button></div>
    </div>`;
}

// ── create swarm (owner) ──
function createSwarmModal() {
  const { back, close } = modal(
    "Create a swarm",
    html`<div class="cmodal-path">You'll be the owner. The group's private key is generated here and never leaves this machine.</div>
      <label class="mut" style="font-size:11px;margin-top:10px;display:block">Swarm name</label>
      <input class="input swname" placeholder="e.g. Home rig" style="width:100%" maxlength="128"/>`,
    html`<button class="btn ghost sm swcancel">Cancel</button><button class="btn sm brand swdo">Create</button>`,
  );
  const name = $(".swname", back);
  name.focus();
  $(".swcancel", back).onclick = close;
  $(".swdo", back).onclick = async () => {
    const label = (name.value || "").trim();
    if (!label) {
      toast("Give the swarm a name");
      return;
    }
    try {
      await call("create_swarm", { label });
      toast(`Created “${label}”`);
      close();
      renderSwarms();
    } catch (e) {
      toast(`Create failed: ${e}`);
    }
  };
}

// ── approve member (owner): choose grant → paste request(s) → preview fingerprint(s) → approve →
// hand back credential(s). Grant is three-way (M5 dedicated control identity): Consume (serve), Control
// (a CAP_CONTROL-only credential on the member's control key), or Both (two credentials — control and
// consume bind different keys, so there is no single-key "both"). ──
const GRANT_OPTIONS = [
  { v: "consume", label: "Use models", title: "A member who can use your private models (no rig control)" },
  { v: "control", label: "Control rig", title: "A control-only device: can flip your rigs' model scope (incl. publish). No serve access." },
  { v: "both", label: "Both", title: "Two credentials — consume on their consumer key, control on their control key" },
];

function approveMemberModal(swarmPublicKey, swarmLabel) {
  const { back, close } = modal(
    `Add a member to “${swarmLabel}”`,
    html`<div class="cmodal-path">Choose what to grant, then paste the enrollment request(s) the person sent you. Confirm their fingerprint with them (voice/in person) before approving — that's what stops you enrolling the wrong key.</div>
      <label class="mut" style="font-size:11px;margin-top:10px;display:block">What to grant</label>
      ${segmented("grant", GRANT_OPTIONS, "consume")}
      <label class="mut swreqlabel" style="font-size:11px;margin-top:10px;display:block">Enrollment request</label>
      <textarea class="input mono swreq" rows="3" placeholder="openhydra:enroll:…   or the request JSON" style="width:100%;font-size:11px"></textarea>
      <div class="swctlreqwrap" style="display:none">
      <label class="mut" style="font-size:11px;margin-top:10px;display:block">Control request (their second magnet, from their control key)</label>
      <textarea class="input mono swctlreq" rows="3" placeholder="openhydra:enroll:…   (control key)" style="width:100%;font-size:11px"></textarea>
      </div>
      <div class="row" style="margin-top:8px"><button class="btn outline sm swpreview">Preview</button></div>
      <div class="swpreviewout" style="margin-top:8px"></div>`,
    html`<button class="btn ghost sm swcancel">Close</button>`,
  );
  let grant = "consume";
  const out = $(".swpreviewout", back);
  const foot = $(".cmodal-f", back);
  $(".swcancel", back).onclick = close;
  wireSegmented(back, "grant", (v) => {
    grant = v;
    $(".swctlreqwrap", back).style.display = v === "both" ? "" : "none";
    $(".swreqlabel", back).textContent =
      v === "control" ? "Control request (from their control key)" : "Enrollment request";
    // A grant change invalidates any prior preview.
    out.replaceChildren();
    setHTML(foot, html`<button class="btn ghost sm swcancel">Close</button>`);
    $(".swcancel", back).onclick = close;
  });

  $(".swpreview", back).onclick = async () => {
    const req = ($(".swreq", back).value || "").trim();
    const ctlReq = ($(".swctlreq", back)?.value || "").trim();
    if (!req) {
      toast("Paste a request first");
      return;
    }
    if (grant === "both" && !ctlReq) {
      toast("Paste the control request too (their second magnet)");
      return;
    }
    setHTML(out, html`<span class="mut" style="font-size:11.5px">Verifying…</span>`);
    try {
      // Preview the primary request; for "both" preview the control request as well and show both.
      const primary = await call("preview_enroll_request", { request: req });
      const cards = [await requestCardHtml(primary, grant === "control" ? "control" : "consume")];
      if (grant === "both") {
        const ctl = await call("preview_enroll_request", { request: ctlReq });
        cards.push(await requestCardHtml(ctl, "control"));
      }
      setHTML(out, html`${cards}<label class="mut" style="font-size:11px;margin-top:10px;display:block">Label for this member</label><input class="input swmlabel" value="${primary.label || ""}" placeholder="e.g. Sam's MacBook" style="width:100%" maxlength="128"/>`);
      setHTML(foot, html`<button class="btn ghost sm swcancel2">Close</button><button class="btn sm brand swapprove">Approve &amp; issue</button>`);
      $(".swcancel2", back).onclick = close;
      $(".swapprove", back).onclick = () => doApprove(back, close, swarmPublicKey, grant, req, ctlReq);
    } catch (e) {
      setHTML(out, html`<div class="cardfail">✕ ${String(e)}</div>`);
      setHTML(foot, html`<button class="btn ghost sm swcancel3">Close</button>`);
      $(".swcancel3", back).onclick = close;
    }
  };
}

// A verified-request preview card. `kind` labels what this key will be granted so the owner sees, per
// request, whether it's the consume key or the control key.
async function requestCardHtml(r, kind) {
  const fp = await fingerprintOf(r.member_public_key);
  const tag =
    kind === "control"
      ? html`<span class="badge secondary" title="This key will get a control-only credential">🔒 control key</span>`
      : html`<span class="badge secondary" title="This key will get a serve/consume credential">consume key</span>`;
  return html`<div class="card pad" style="font-size:11.5px;margin-bottom:6px">
    <div><b>${r.label || "member"}</b> <span class="badge ok">✔ request signed</span> ${tag}</div>
    <div class="mut mono" style="margin-top:4px;font-size:11px" title="Confirm this with them out-of-band">${fp}</div>
    <div class="mut" style="margin-top:2px">id ${peerShort(r.member_openhydra_peer_id)}</div>
    </div>`;
}

async function doApprove(back, close, swarmPublicKey, grant, request, controlRequest) {
  const memberLabel = ($(".swmlabel", back)?.value || "").trim();
  try {
    const approved = await call("swarm_approve_member", {
      swarmPublicKey,
      request,
      controlRequest: grant === "both" ? controlRequest : null,
      memberLabel,
      ttlSecs: CRED_TTL_SECS,
      grant,
    });
    const boxes = [];
    if (approved.consume)
      boxes.push(
        credBox(
          "Consume credential",
          approved.consume.magnet,
          "Lets the device use your private models. Send it to the member.",
          0,
        ),
      );
    if (approved.control)
      boxes.push(
        credBox(
          "🔒 Control credential",
          approved.control.magnet,
          "Lets the device remote-set your rigs' model scope (incl. publish). Control only — no serve access. Send it to the member.",
          1,
        ),
      );
    setHTML($(".cmodal-b", back), html`<div class="cmodal-path">Approved. Send the credential${boxes.length > 1 ? "s" : ""} back to the member — they paste ${boxes.length > 1 ? "them" : "it"} into “Join a swarm” to finish. Signed, no secret inside.</div>${boxes}`);
    setHTML($(".cmodal-f", back), html`<button class="btn ghost sm swdone">Done</button>`);
    if (approved.consume)
      $(".swcopy0", back).onclick = copyBtnRow(approved.consume.magnet, "Consume credential copied");
    if (approved.control)
      $(".swcopy1", back).onclick = copyBtnRow(approved.control.magnet, "Control credential copied");
    $(".swdone", back).onclick = () => {
      close();
      renderSwarms();
    };
  } catch (e) {
    failToast("Approve failed", e);
  }
}

// ── control a rig (member, M5): send a signed REMOTE_SCOPE_SET to flip a model's scope ──
function remoteScopeModal(swarmPublicKey, swarmLabel) {
  const lab = (text) => html`<label class="mut" style="font-size:11px;margin-top:10px;display:block">${text}</label>`;
  const { back, close } = modal(
    `Control a rig in “${swarmLabel}”`,
    html`<div class="cmodal-path">Flip one of this rig owner's shared models between Private and Global from here. You'll need the rig's peer id (shown in its app's Peers view) and the model's name. The rig verifies your control credential before applying — and can refuse to publish if its owner turned remote publishing off.</div>
      ${lab("Rig peer id")}
      <input class="input mono swrig" placeholder="12D3KooW…" style="width:100%;font-size:10.5px"/>
      ${lab("Model")}
      <input class="input swrmodel" placeholder="e.g. llama3.1:8b" style="width:100%"/>
      ${lab("New scope")}
      <select class="input swrscope" style="width:100%">
      <option value="private">Private — swarm members only</option>
      <option value="global">Global — public / marketplace</option>
      <option value="device">Device — loopback only</option>
      </select>
      <div class="swrout" style="margin-top:10px"></div>`,
    html`<button class="btn ghost sm swcancel">Cancel</button><button class="btn sm brand swrsend">Send to rig</button>`,
  );
  $(".swcancel", back).onclick = close;
  $(".swrig", back).focus();
  $(".swrsend", back).onclick = async () => {
    const provider = ($(".swrig", back).value || "").trim();
    const model = ($(".swrmodel", back).value || "").trim();
    const scope = $(".swrscope", back).value;
    if (!provider || !model) {
      toast("Enter the rig peer id and the model");
      return;
    }
    // M1 consent surface: making a model Global is public exposure — the app confirms it in a native
    // dialog before sending.
    const out = $(".swrout", back);
    // Going Global asks first (native dialog): the note mustn't claim it's already sending.
    setHTML(out, html`<span class="mut" style="font-size:11.5px">${scope === "global" ? "Confirm in the dialog; then this dials the rig and sends the change…" : "Dialing the rig and sending…"}</span>`);
    try {
      const ack = await call("swarm_remote_scope", {
        swarmPublicKey,
        provider,
        model,
        scope,
      });
      setHTML(out, html`<div class="card pad" style="font-size:11.5px"><span class="badge ok">✔ applied</span> ${ack}</div>`);
      toast("Rig updated");
    } catch (e) {
      setHTML(out, isCancelled(e) ? html`` : html`<div class="cardfail">✕ ${String(e)}</div>`);
    }
  };
}

// ── join a swarm (member): pick a role, generate the request(s) to send, then paste the credential(s)
// you get back. Role (M5 dedicated control identity): Use models (consume key), Control rig (a
// dedicated control key — no serve access), or Both (a request from each key). "Both" is inherently two
// credentials because control and consume bind different keys. ──
const ROLE_OPTIONS = [
  { v: "consume", label: "Use models", title: "Request access to use this swarm's private models" },
  { v: "control", label: "Control rig", title: "Request control-only access — flip the owner's rig model scope. No serve access." },
  { v: "both", label: "Both", title: "Request both — one credential per key (consume + control)" },
];

function joinSwarmModal() {
  const { back, close } = modal(
    "Join a swarm",
    html`<div class="cmodal-path"><b>Have an invite link?</b> Paste it here: your app asks the owner's, and you're in once they approve.</div>
      <textarea class="input mono swinvite-in" rows="2" placeholder="openhydra:invite:…" style="width:100%;font-size:11px;margin-top:6px"></textarea>
      <div class="row" style="margin-top:6px"><button class="btn brand sm swjoininvite">Join with the invite</button></div>
      <div class="swinviteout" style="margin-top:6px"></div>
      <hr style="border:0;border-top:1px solid var(--line);margin:14px 0"/>
      <div class="cmodal-path">No invite? Two steps. Pick what you want, generate your request(s) and send them to the swarm's owner (any channel — they're public). When they send the credential(s) back, paste them below to finish.</div>
      <label class="mut" style="font-size:11px;margin-top:10px;display:block">What you want</label>
      ${segmented("role", ROLE_OPTIONS, "consume")}
      <label class="mut" style="font-size:11px;margin-top:10px;display:block">A name for this device (the owner sees it)</label>
      <input class="input swdev" placeholder="e.g. Sam's MacBook" style="width:100%" maxlength="128"/>
      <label class="mut" style="font-size:11px;margin-top:8px;display:block">Swarm key (optional — pin which swarm you're joining)</label>
      <input class="input mono swhint" placeholder="group public key (optional)" style="width:100%;font-size:10.5px"/>
      <div class="row" style="margin-top:8px"><button class="btn outline sm swgen">Generate my request</button></div>
      <div class="swgenout" style="margin-top:8px"></div>
      <hr style="border:0;border-top:1px solid var(--line);margin:14px 0"/>
      <label class="mut" style="font-size:11px;display:block">Paste the credential the owner sent back</label>
      <textarea class="input mono swcred" rows="3" placeholder="openhydra:cred:…   or the credential JSON" style="width:100%;font-size:11px;margin-top:6px"></textarea>
      <div class="swcred2wrap" style="display:none">
      <label class="mut" style="font-size:11px;margin-top:8px;display:block">Second credential (the 🔒 control one, for “Both”)</label>
      <textarea class="input mono swcred2" rows="3" placeholder="openhydra:cred:…   (control)" style="width:100%;font-size:11px;margin-top:6px"></textarea>
      </div>
      <div class="row" style="margin-top:8px"><button class="btn outline sm swcredpreview">Preview</button><button class="btn brand sm swaccept" style="display:none">Add swarm</button></div>
      <div class="swcredout" style="margin-top:8px"></div>`,
    html`<button class="btn ghost sm swcancel">Close</button>`,
    600,
  );
  let role = "consume";
  const dev = $(".swdev", back);
  const hint = $(".swhint", back);
  const genOut = $(".swgenout", back);
  const acceptBtn = $(".swaccept", back);
  dev.focus();
  $(".swcancel", back).onclick = close;
  $(".swjoininvite", back).onclick = async () => {
    const invite = ($(".swinvite-in", back).value || "").trim();
    if (!invite) return toast("Paste the invite link first");
    try {
      const p = await call("preview_swarm_invite", { invite });
      await call("swarm_join", { invite, label: (dev.value || "").trim() || "my device" });
      setHTML($(".swinviteout", back), html`<div class="mut" style="font-size:12px">Asked to join <b>${p.swarm_label || "the swarm"}</b>. ${p.approves_by_itself ? "This link lets you in directly — a few seconds." : "Waiting for the owner to approve; this page shows when you're in."}</div>`);
      renderSwarms();
    } catch (e) {
      failToast("Couldn't join", e);
    }
  };
  wireSegmented(back, "role", (v) => {
    role = v;
    $(".swcred2wrap", back).style.display = v === "both" ? "" : "none";
  });

  $(".swgen", back).onclick = async () => {
    const label = (dev.value || "").trim();
    if (!label) {
      toast("Name this device first");
      return;
    }
    setHTML(genOut, html`<span class="mut" style="font-size:11.5px">Signing…</span>`);
    try {
      const r = await call("swarm_enroll_request", {
        swarm: (hint.value || "").trim() || null,
        label,
        role,
      });
      const boxes = [];
      if (r.consume)
        boxes.push(credBox("Enrollment request", r.consume.magnet, "Send this to the owner.", 0));
      if (r.control)
        boxes.push(
          credBox("🔒 Control request", r.control.magnet, "Send this too — it's from your control key.", 1),
        );
      setHTML(genOut, html`${boxes}`);
      if (r.consume) $(".swcopy0", back).onclick = copyBtnRow(r.consume.magnet, "Request copied");
      if (r.control) $(".swcopy1", back).onclick = copyBtnRow(r.control.magnet, "Control request copied");
    } catch (e) {
      setHTML(genOut, html`<div class="cardfail">✕ ${String(e)}</div>`);
    }
  };

  const cred = $(".swcred", back);
  const cred2 = $(".swcred2", back);
  const credOut = $(".swcredout", back);
  let previewed = null; // { credential, control_credential|null }

  $(".swcredpreview", back).onclick = async () => {
    const text = (cred.value || "").trim();
    const text2 = (cred2?.value || "").trim();
    if (!text) {
      toast("Paste a credential first");
      return;
    }
    if (role === "both" && !text2) {
      toast("Paste the second (control) credential too");
      return;
    }
    setHTML(credOut, html`<span class="mut" style="font-size:11.5px">Verifying…</span>`);
    acceptBtn.style.display = "none";
    previewed = null;
    try {
      const c1 = await call("preview_swarm_credential", { credential: text });
      const cards = [credentialCardHtml(c1, await fingerprintOf(c1.swarm_public_key))];
      if (role === "both") {
        const c2 = await call("preview_swarm_credential", { credential: text2 });
        cards.push(credentialCardHtml(c2, await fingerprintOf(c2.swarm_public_key)));
      }
      setHTML(credOut, html`${cards}`);
      previewed = { credential: text, control_credential: role === "both" ? text2 : null };
      acceptBtn.style.display = "";
    } catch (e) {
      setHTML(credOut, html`<div class="cardfail">✕ ${String(e)}</div>`);
    }
  };

  acceptBtn.onclick = async () => {
    if (!previewed) return;
    try {
      const v = await call("swarm_accept_credential", {
        credential: previewed.credential,
        controlCredential: previewed.control_credential,
        label: null,
      });
      toast(`Joined “${v.label || "swarm"}”`);
      close();
      renderSwarms();
    } catch (e) {
      toast(`Couldn't join: ${e}`);
    }
  };
}

// A verified-credential preview card, tagged by the capability it grants so the member sees whether a
// pasted credential is a consume or a 🔒 control credential.
function credentialCardHtml(c, fp) {
  const caps = Number(c.capabilities || 0);
  const isControl = (caps & 2) !== 0 && (caps & 1) === 0; // CAP_CONTROL without CAP_SERVE
  const tag = isControl
    ? html` <span class="badge secondary">🔒 control</span>`
    : (caps & 2) !== 0
      ? html` <span class="badge secondary">consume + control</span>`
      : "";
  return html`<div class="card pad" style="font-size:11.5px;margin-bottom:6px">
    <div><b>${c.swarm_label || "swarm"}</b> <span class="badge ok">✔ signature valid</span>${tag}</div>
    <div class="mut mono" style="margin-top:4px;font-size:11px">${fp}</div>
    <div class="mut" style="margin-top:2px">expires ${new Date(Number(c.expires_at)).toLocaleDateString()}</div>
    </div>`;
}

// A fingerprint helper: the backend already computes fingerprints for stored keys, but a freshly
// previewed request/credential carries the raw public key — derive its display fingerprint the same
// way the backend does (SHA-256[..8], grouped upper-hex) so both agree.
async function fingerprintOf(publicKeyHex) {
  try {
    if (!/^[0-9a-fA-F]+$/.test(publicKeyHex)) return "invalid-key";
    const bytes = new Uint8Array(publicKeyHex.match(/.{1,2}/g).map((h) => parseInt(h, 16)));
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    const hex = [...digest.slice(0, 8)].map((b) => b.toString(16).padStart(2, "0").toUpperCase()).join("");
    return hex.match(/.{1,4}/g).join(" ");
  } catch {
    return "";
  }
}
