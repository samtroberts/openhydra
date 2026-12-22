// The short suggestions shown under a chat's first answer from another computer (owner, 18 Dec 2026:
// "a repository of multiple messages"). One at a time, in turn, each with one thing to do.
//
// This file is the one place for them. A message is:
//   id     kept in storage, never reused for another message (lower-case letters only);
//   when   (c) => whether it is true and useful for this computer now (`c`: the facts, below);
//   title  short, may be a question; body: one sentence; cta: its button, a few words;
//   then what the button does, one of:
//     flow   a short guide of two to four steps (the tour's coach cards, shell.js). Each step is
//            { go, at, side, align, title, body }: `go` the screen it is on ("screen|key=value", as the
//            page's "go" action takes it; left out: the screen the last step was on), `at` the control
//            it points at (a CSS selector: classes, ids, [attr="value"], [attr^="value"], descendants),
//            `side` "below" (the default) or "right", `align` "right" for a control at the right edge.
//            A step says one true thing and the person does the pressing: a guide never starts
//            sharing, changes a setting, spends or sends anything by itself.
//     act    "copy" (arg: the text) or "open" (arg: an https address, opened in the browser through
//            the app's open_external; `done` is the line said after) for a message with nothing to show.
//   ask    true for a message that asks a favour (stricter rules, below).
//   whole  true to show the body whole under the title; otherwise the card shows the body's first
//          sentence and the rest behind More (s-chat.js). For a body that says what the button does.
// Every sentence must be true of the app as it is: add a message here only for something that works
// today. No em dashes; simple words.
//
// The rules, kept calm on purpose:
//   - under the first answer from another computer in a chat, as before; never during the tour;
//   - at most one new message a day; a chat keeps the one it was given;
//   - "Not now" puts that message away for good; three in a row puts them all away;
//   - pressing a message's button puts that message away.
// And for an ask, on top:
//   - only once the app has earned it: EARNED answers from other computers (counted here, in the
//     page's own storage; nothing is sent);
//   - at most one ask in ASK_DAYS days, never two asks in a row, never in a private deployment;
//   - "Not now" on an ask counts double towards putting them all away.
// "Show suggestions again" (Settings › Help and about) brings back what was put away.
import { store } from "../storage.js";
import { REPO, DISCORD_URL } from "../feedback.js";

/** Where the app is downloaded (the same link a card's share message carries). */
export const GET_APP = "https://openhydra.co/downloads";
/** The post the X message opens, for the person to change and post themselves: the app's own words, and where to get it. */
export const POST_TEXT = `I'm trying OpenHydra, a network of people's own devices running AI models for each other. ${GET_APP}`;
/** X's own page for writing a post with the text filled in (as a card's X button opens it, s-cards.js). */
export const POST_URL = `https://twitter.com/intent/tweet?text=${encodeURIComponent(POST_TEXT)}`;

/** A computer worth calling powerful: a graphics card with 8 GB or more of its own, or 32 GB of memory. */
export function strongComputer(sys) {
  if (!sys) return false;
  const g = (sys.gpus || [])[0];
  return (!!g && !g.unified && +g.vram_bytes >= 8e9) || +sys.ram_bytes >= 32 * 2 ** 30;
}

// ── the guides ──
const START_SHARING = { at: '.tbar [data-act="shareStart"]', align: "right", title: "Start when you're ready",
  body: "Press Share this device to start. Pause or stop from the same place at any time." };
const SHARE_FLOW = [
  { go: "share|shareTab=models", at: '.main .tabs [data-arg="shareTab=models"]', title: "Pick what to share",
    body: "The Models tab lists the models on this device. You choose which to share and who can use each one." },
  START_SHARING,
];
const SCHEDULE_FLOW = [
  { go: "share|shareTab=schedule", at: '.main [data-act="schedToggle"]', align: "right", title: "Turn the scheduler on",
    body: "Switch on Use the scheduler and the hours below are put in force." },
  { at: "#sched", title: "Paint your hours", body: "Click or drag across the hours to paint when this device shares." },
  { at: '.main [data-act="schedPreset"]', title: "Or start from a preset", body: "Pick one of these to fill the week, then change any hour you like." },
];
const createFlow = (kind, what, models) => [
  { go: `create|createTab=${kind}`, at: "#cr-prompt", title: "Say what you want", body: `Describe the ${what} in a sentence or two.` },
  { at: '.main select[aria-label="Model"]', title: "Pick a model", body: `These are the ${models} models people share right now.` },
  { at: '.main [data-act="generate"]', title: "Press Generate", body: "What you make stays on this device. With “Keep what I make in Create” off in Settings, it goes when you quit." },
];

/**
 * `c`, the facts: { sharing, strong, pub, engine, local, media: { image, audio, video }, groups, checks }:
 * sharing is on in any form; a powerful computer; on the public network (not a private deployment);
 * an engine is running here; a model is on this computer; a model of that kind is reachable now (as
 * Create lists them); this computer's private groups (null while not known); "Allow authenticity
 * checks" is on (null while not known).
 */
export const NUDGES = [
  { id: "share", when: (c) => !c.sharing,
    title: "That answer came from a peer. Your device can answer too.",
    body: "Share a model you run and get a card to send. Pause any time.",
    cta: "Share this device", flow: SHARE_FLOW },
  { id: "schedule", when: (c) => c.strong,
    title: "Have a powerful gaming rig? Share it on a schedule.",
    body: "Pick the hours you aren't playing. OpenHydra shares only then.",
    cta: "Set a schedule", flow: SCHEDULE_FLOW },
  { id: "invite", when: (c) => c.pub,
    title: "Know someone with a powerful rig? Bring them into the herd.",
    body: "Send them OpenHydra. The more peers share, the more models everyone can use.",
    cta: "Copy the link", act: "copy", arg: GET_APP },
  { id: "tinker", when: (c) => !c.sharing,
    title: "Do you tinker with open-weight models? Run them here and get discovered.",
    body: "Share one and people on the network can find it on their Models page.",
    cta: "Share a model", flow: [
      { go: "models|modelTab=explore", at: '.main .tabs [data-arg="modelTab=explore"]', title: "Where people look",
        body: "Everyone's Models page lists the models people share now. Share one with everyone and it is listed here too." },
      START_SHARING,
    ] },
  { id: "idle", when: (c) => !c.strong,
    title: "Is this device idle at night? Let it answer while you sleep.",
    body: "The scheduler shares only in the hours you pick.",
    cta: "Set a schedule", flow: SCHEDULE_FLOW },
  { id: "priority", when: (c) => !c.sharing && c.pub,
    title: "Share a model and your own questions go first.",
    body: "When the network is busy, peers that answer for others are served before those that don't.",
    cta: "Share this device", flow: SHARE_FLOW },
  { id: "card", when: (c) => c.sharing,
    title: "Sharing a model? Send a card so friends can use it.",
    body: "A card is a link. Whoever opens it finds your model.",
    cta: "Make a card", flow: [
      { go: "cards|cardTab=mine", at: '.main .ph [data-arg="cardnew"]', align: "right", title: "Make a card",
        body: "Press New card, pick a model and choose who can use it." },
      { at: '.main .tabs [data-arg="cardTab=mine"]', title: "Your cards stay here", body: "Every card you make is kept in My cards, to send again later." },
    ] },
  { id: "tools", when: () => true,
    title: "Use these models from your coding tools.",
    body: "Claude Code, Codex and others, through one address on this device.",
    cta: "Connect a tool", flow: [
      { go: "connect|connectTab=tools", at: '.main .ph [data-act="copyEndpoint"]', align: "right", title: "One address",
        body: "Tools that speak the OpenAI or Anthropic API use this one address on this device." },
      { at: '.main .tabs [data-arg="connectTab=tools"]', title: "Connect in one click",
        body: "On the Tools tab, Connect writes the setup into a tool's own config for you, and backs yours up first." },
    ] },
  { id: "discover", when: (c) => c.pub,
    title: "Looking for a model to run? Find one that fits this device.",
    body: "Discover searches Hugging Face and shows what runs here.",
    cta: "Open Discover", flow: [
      { go: "models|modelTab=discover", at: "#dcq", title: "Search for a model", body: "Type a model's name and press Enter." },
      { at: '.main [data-arg="dc.fits"]', title: "Only what fits", body: "Fits this device shows only the models known to run here." },
    ] },
  // ── what else the app does (18 Dec 2026) ──
  { id: "picture", when: (c) => !!c.media?.image,
    title: "Did you know you can make pictures here too?",
    body: "Create makes images with models people share.",
    cta: "Make a picture", flow: createFlow("image", "picture", "image") },
  { id: "sound", when: (c) => !!c.media?.audio,
    title: "Want music or other sound? Make it in Create.",
    body: "Create makes audio with models people share.",
    cta: "Make a sound", flow: createFlow("audio", "sound", "audio") },
  { id: "clip", when: (c) => !!c.media?.video,
    title: "Want a short video clip? Make one in Create.",
    body: "Create makes short clips with models people share.",
    cta: "Make a clip", flow: createFlow("video", "clip", "video") },
  { id: "addcard", when: (c) => c.pub,
    title: "Has a friend sent you a card? Add it to use their model.",
    body: "Paste their link and their model shows up in your model list.",
    cta: "Add a card", flow: [
      { go: "cards|cardTab=received", at: '.main .tabs [data-arg="cardTab=received"]', title: "Cards you add", body: "Cards you add are listed on this tab." },
      { at: '.main .ph [data-arg="cardadd"]', align: "right", title: "Add one",
        body: "Press Add a card, then paste the link or open the file your friend sent." },
    ] },
  { id: "keycard", when: (c) => c.pub && c.local,
    title: "Share a model without listing it? Send a card that works as a key.",
    body: "Anyone who holds the card can use your model. You can cancel the card at any time.",
    cta: "Show me", flow: [
      { go: "cards|cardTab=mine", at: '.main .ph [data-arg="cardnew"]', align: "right", title: "Start a new card",
        body: "Press New card and pick the model. Then choose Only people who hold the card." },
      { at: '.main .tabs [data-arg="cardTab=mine"]', title: "Cancel it here", body: "Your cards are kept in My cards. A card that works as a key can be cancelled there." },
    ] },
  { id: "groups", when: (c) => c.groups === 0,
    title: "Share only with your own devices or your team?",
    body: "A private group lets only the people and devices you approve use its models.",
    cta: "Show me", flow: [
      { go: "groups|groupId=null", at: '.main .ph [data-arg="groupcreate"]', align: "right", title: "Create a group",
        body: "Make one for your team or your own devices. No password is passed around." },
      { at: '.main .ph [data-arg="groupjoin"]', align: "right", title: "Or join one", body: "Got an invitation from someone? Join their group with it." },
    ] },
  { id: "engine", when: (c) => c.engine === false,
    title: "Want to run models on this device? Start with an engine.",
    body: "An engine is the app that runs a model, such as Ollama. OpenHydra can install some for you.",
    cta: "Show me", flow: [
      { go: "engines", at: '.main [data-eng="ollama"]', side: "right", title: "Engines on this device",
        body: "Each card says whether an engine is installed and running, with Install or Start where the app can do it." },
      { at: '.main .ph [data-act="engineRescan"]', align: "right", title: "Started one yourself?", body: "Press Rescan and OpenHydra looks for it again." },
    ] },
  { id: "checks", when: (c) => c.sharing && c.pub && c.checks === false,
    title: "Let other people check that you run the model you say.",
    body: "Passing their checks raises your trust level.",
    cta: "Show me", flow: [
      { go: "share|shareTab=limits", at: '.main .tabs [data-arg="shareTab=limits"]', title: "Trust and control", body: "The checks are switched on from the Limits tab." },
      { at: '.main [data-arg="authenticity_checks"]', align: "right", title: "Allow authenticity checks",
        body: "With this on, other people's apps can test that you run the model you say. It applies the next time sharing starts." },
    ] },
  { id: "limits", when: (c) => c.sharing,
    title: "Sharing? You set how much this device gives.",
    body: "Cap the memory models may use, and hold sharing on battery.",
    cta: "Show me", flow: [
      { go: "share|shareTab=limits", at: "#memcap", align: "right", title: "Memory for models", body: "Models larger than this aren't offered to anyone." },
      { go: "share|shareTab=schedule", at: '.main [data-arg="not_on_battery"]', align: "right", title: "Not on battery",
        body: "With this on, sharing waits while this device runs on battery." },
    ] },
  // ── asks: a favour, only once earned (the rules above) ──
  { id: "github", ask: true, when: (c) => c.pub,
    title: "Have an idea, or found a bug? Post it on GitHub.",
    body: "Ideas and questions go in Discussions. Bugs go through Feedback, at the bottom of the window.",
    cta: "Open GitHub", act: "open", arg: `${REPO}/discussions`, done: "Opened GitHub in your browser." },
  { id: "post", ask: true, when: (c) => c.pub,
    title: "Like OpenHydra? Tell people on X.",
    body: "This opens a post you can change before you send it. Nothing is posted for you.",
    cta: "Write a post", act: "open", arg: POST_URL, whole: true, done: "Opened X in your browser. Nothing is posted until you post it there." },
  { id: "discord", ask: true, when: (c) => c.pub,
    title: "Want to talk with other people who use OpenHydra?",
    body: "Ask questions and share what you run on the OpenHydra Discord.",
    cta: "Open Discord", act: "open", arg: DISCORD_URL, done: "Opened Discord in your browser." },
];

const KEY = "oh_nudges", OFF_AFTER = 3;
/** Answers from other computers before the app asks a favour. */
export const EARNED = 10;
/** Days between two asks, at the least. */
export const ASK_DAYS = 7;
const DAY_MS = 86400000;
const today = (now = Date.now()) => new Date(now).toISOString().slice(0, 10);
const dayStr = (v) => (typeof v === "string" && /^\d{4}-\d{2}-\d{2}$/.test(v) ? v : "");
const count = (v) => (Number.isInteger(v) && v > 0 ? v : 0);
/**
 * What is kept: { done: [ids put away], last: id shown last, day: the day it was first shown, nos:
 * "Not now" in a row (an ask counts two), off, good: answers from other computers, askDay: the day an
 * ask was last shown }.
 */
export function nudgeState() {
  const s = store.get(KEY, null) || {};
  const done = Array.isArray(s.done) ? s.done.filter((x) => typeof x === "string").slice(0, 64) : [];
  // Before there were several: the one message, answered or put away.
  if (store.get("oh_offer_done", false) && !done.includes("share")) done.push("share");
  return { done, last: typeof s.last === "string" ? s.last : "", day: typeof s.day === "string" ? s.day : "", nos: count(s.nos), off: s.off === true, good: count(s.good), askDay: dayStr(s.askDay) };
}
const save = (s) => store.set(KEY, s);
export const nudgeById = (id) => NUDGES.find((n) => n.id === id) || null;
const isAsk = (id) => !!nudgeById(id)?.ask;

/** Whether an ask may be shown now: earned, on the public network, none in the last ASK_DAYS days, and the last message shown wasn't one. */
export function askAllowed(c, s = nudgeState(), now = Date.now()) {
  if (!c.pub || s.good < EARNED || isAsk(s.last)) return false;
  return !s.askDay || Date.parse(today(now)) - Date.parse(s.askDay) >= ASK_DAYS * DAY_MS;
}

/**
 * The message for a chat that has none yet: the next one in turn that fits and isn't put away, or
 * null (all put away, switched off, or one was already given today). Remembers it as shown.
 */
export function nextNudge(c, now = Date.now()) {
  const s = nudgeState();
  if (s.off) return null;
  const day = today(now);
  // Today's message goes to every chat today, while it still fits; no second one on the same day.
  if (s.day === day) return NUDGES.find((n) => n.id === s.last && !s.done.includes(n.id) && n.when(c)) || null;
  const asks = askAllowed(c, s, now);
  const fits = NUDGES.filter((n) => !s.done.includes(n.id) && n.when(c) && (!n.ask || asks));
  if (!fits.length) return null;
  const at = NUDGES.findIndex((n) => n.id === s.last);
  const next = fits.find((n) => NUDGES.indexOf(n) > at) || fits[0];
  save({ ...s, last: next.id, day, ...(next.ask ? { askDay: day } : {}) });
  return next;
}
/** "Not now": that message is put away; three in a row put them all away (an ask counts two). Returns whether all are off now. */
export function nudgeNo(id) {
  const s = nudgeState(), nos = s.nos + (isAsk(id) ? 2 : 1);
  save({ ...s, done: [...new Set([...s.done, id])], nos, off: s.off || nos >= OFF_AFTER });
  return nos >= OFF_AFTER;
}
/** Its button was pressed: put away, and the count of "Not now" starts again. */
export function nudgeDone(id) {
  const s = nudgeState();
  save({ ...s, done: [...new Set([...s.done, id])], nos: 0 });
}
/** An answer came from another computer: counted towards EARNED (kept here only, never sent). */
export function nudgeGood() {
  const s = nudgeState();
  if (s.good < 1000) save({ ...s, good: s.good + 1 });
}
/** "Show suggestions again": nothing is put away or switched off any more. What was counted stays, and so do the ask rules. */
export function nudgesAgain() {
  const s = nudgeState();
  store.set("oh_offer_done", false);
  save({ ...s, done: [], nos: 0, off: false });
}
