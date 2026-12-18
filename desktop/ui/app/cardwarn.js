// Cards already sent, when who can use a model changes (card access design 4.3). Before any change
// of a model's reach (the card maker, Share models' "Who can use it", choosing its groups, switching
// it off), the app counts the cards this computer made for it that are still in date and would stop
// working, and asks first. Nothing is asked when no card would stop.
//
// A card is public (it needs the model shared with everyone), for one group (it needs the model
// shared privately with that group), or works as a key (it needs the model shared with card holders).
import { call } from "../bridge.js";
import { displayModelName, publicName } from "../models.js";
import { confirmAsk } from "./core.js";

/**
 * How many of `cards` (made_cards' entries) for `model` stop if it goes to `to`: "global",
 * "private" (limited to `swarms`, or every group you own when empty), "device" or "off".
 * `{ public, group, holder }`.
 */
export function cardsThatStop(cards, model, to, swarms = [], now = Date.now()) {
  const names = new Set([model, publicName(model)]);
  const out = { public: 0, group: 0, holder: 0 };
  for (const c of cards || []) {
    if (!c || !names.has(c.model) || c.status === "expired" || Number(c.expires_at_ms) <= now) continue;
    if (c.kind === "holder" && c.access && c.access.status === "cancelled") continue;
    const kind = c.kind === "private" ? "group" : c.kind === "holder" ? "holder" : "public";
    let stops = false;
    if (to === "off" || to === "device") stops = true;
    // A holder card isn't cancelled by a change: it is paused, and works again if the model goes back
    // to card holders (design 4.3, D9). It is counted with the cards that stop working for now.
    else if (to === "private") stops = kind === "public" || kind === "holder" || (kind === "group" && swarms.length > 0 && !swarms.includes(c.swarm));
    else if (to === "holder") stops = kind === "public";   // group cards keep working (their groups are carried over)
    else if (to === "global") stops = false;   // public cards start working; group and holder cards keep working
    if (stops) out[kind]++;
  }
  return out;
}
const WORD = { public: "public card", group: "group card", holder: "holder card" };
const count = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
/** The warning's sentence, or "" when no card stops. */
export function stopWords(model, n) {
  const parts = Object.keys(WORD).filter((k) => n[k] > 0).map((k) => count(n[k], WORD[k]));
  const total = n.public + n.group + n.holder;
  if (!total) return "";
  const list = parts.length > 1 ? parts.slice(0, -1).join(", ") + " and " + parts[parts.length - 1] : parts[0];
  return `${count(total, "card")} you sent for ${displayModelName(model)} will stop working: ${list}. People who hold them will be told the model isn't available.`;
}
/**
 * Ask before a change that stops cards already sent. True to go on (no card stops, the list can't
 * be read, or the user chose Change anyway); false when the user chose Cancel.
 */
export async function warnCardsStop(model, to, swarms = []) {
  let list = [];
  try { list = (await call("made_cards"))?.cards || []; } catch { return true; }
  const body = stopWords(model, cardsThatStop(list, model, to, swarms));
  if (!body) return true;
  return confirmAsk({ title: `Change who can use ${displayModelName(model)}?`, body, yes: "Change anyway", no: "Cancel", danger: true });
}
