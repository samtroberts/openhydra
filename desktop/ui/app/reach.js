// Who a model on this computer is shared with, in words: one place for every screen that words a
// share policy's scope ("global", "private", "holder", "device"), so none falls back to another
// reach's wording. A model only card holders can use ("holder") carries the "no group" mark (64
// zeros) in its group list: that is never a group. A holder model also bound to real groups is
// shared with both, and says so.
import { call } from "../bridge.js";
import { render } from "./core.js";
import { privateDeployment } from "./live.js";

/**
 * "Everyone", worded for where this computer is: OpenHydra's public network, or a private network
 * (public network off), where a model shared with everyone reaches only the computers on that network.
 */
export function everyoneText() {
  if (privateDeployment()) return {
    label: "Everyone on your private network", short: "Private network", listed: "Listed on your private network only, not on OpenHydra's public network",
    line: "Listed on your private network only: every computer on it can find and use it, with or without your card. It isn't OpenHydra's public network.",
    pill: "Private network", icon: "lock", now: "Shared with everyone on your private network now.", row: "shared with everyone on your private network",
    note: "You are sharing it with every computer on your private network. It isn't OpenHydra's public network.", worksFor: "Everyone on your private network", whom: "everyone on your private network",
  };
  return {
    label: "Everyone on OpenHydra", short: "Everyone", listed: "Listed on the public network",
    line: "Listed on the network. Anyone can find it and use it, with or without your card.",
    pill: "Public", icon: "globe", now: "Shared with everyone on OpenHydra now.", row: "shared with everyone",
    note: "You are sharing it with everyone.", worksFor: "Everyone on OpenHydra", whom: "everyone",
  };
}

export const NO_GROUP = "0".repeat(64);
const own = (o, k) => !!o && Object.prototype.hasOwnProperty.call(o, k);
/** A model's scope in a share policy: its own, else the policy's default. */
export const scopeIn = (p, m) => (p && own(p.scopes, m) && p.scopes[m]) || p?.default_scope || "global";
/** The real groups a model is limited to (the "no group" mark left out). */
export const groupsIn = (p, m) => ((p?.swarms || {})[m] || []).filter((k) => k && k !== NO_GROUP);

// The names of the groups this computer is in, read when first needed (and again after a minute).
const names = { at: 0, busy: false, byKey: {} };
function groupName(pk) {
  if (!names.busy && Date.now() - names.at > 60000) {
    names.busy = true;
    call("list_swarms").then((l) => {
      const next = {};
      for (const g of l || []) if (g && g.swarm_public_key) next[g.swarm_public_key] = g.label || "";
      const changed = JSON.stringify(next) !== JSON.stringify(names.byKey);
      names.byKey = next;
      if (changed) render();
    }).catch(() => {}).finally(() => { names.busy = false; names.at = Date.now(); });
  }
  return names.byKey[pk] || "";
}
/** "your group Roberts family", "your groups Roberts family and Studio", "your private groups". */
export function groupWords(keys) {
  const n = keys.map(groupName).filter(Boolean);
  if (!keys.length || n.length !== keys.length) return keys.length === 1 ? "your private group" : "your private groups";
  return n.length === 1 ? `your group ${n[0]}` : `your groups ${n.slice(0, -1).join(", ")} and ${n.at(-1)}`;
}
/**
 * The words for a scope (and the real groups it is limited to): `pill` [text, class] for a short
 * label, `now` a sentence ("Shared with … now."), `row` a few words for a table, `note` a sentence
 * for a model's details.
 */
export function reachText(scope, groups = []) {
  if (scope === "holder") {
    const also = groups.length ? ` and ${groupWords(groups)}` : "";
    return { pill: ["Card holders only", "br"], now: `Shared with people who hold a card${also} now.`, row: groups.length ? `shared with card holders and ${groupWords(groups)}` : "shared with card holders only",
      note: `You are sharing it with people who hold a card${also}. It isn't listed on the network.` };
  }
  if (scope === "device") return { pill: ["This computer only", ""], now: "Only this computer uses it now.", row: "this computer only", note: "Only chats on this computer use it." };
  if (scope === "global") { const e = everyoneText(); return { pill: [e.pill, ""], now: e.now, row: e.row, note: e.note }; }
  // "private" (and any older word): groups.
  const who = groups.length ? groupWords(groups) : "your private groups";
  return { pill: ["Private", "info"], now: groups.length ? `Shared with ${who} now.` : "Shared with a private group now.", row: groups.length ? `shared with ${who} only` : "shared with your groups only",
    note: `You are sharing it with ${who} only, not with everyone on the network.` };
}
