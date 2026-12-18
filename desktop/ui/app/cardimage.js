// The card's picture, made on this computer (design option E: the kept-card ticket, with the owner's
// edits). The layout is ported from openhydra-landing card-preview/og-e.js (itself from the og-options
// build): the card is drawn in the app's CSS px and scaled as a whole.
//
//   cardSvg(f, o)     the card on its own (transparent around it, 4 px margin): what the share sheet
//                     copies. Never has "openhydra.co" under it.
//   ogSvg(f, o)       the 1200×630 version (the card centred on paper), with "openhydra.co" under it
//                     when SHOW_DOMAIN is on.
//   cardFacts(card, extra)   what a picture may show, from a card: its name, reach, price and expiry.
//   renderPng(svg, w, h)     draws the SVG on a canvas at 2× and gives the PNG (a Blob).
//
// The SVG is a picture, never inserted into the page as markup: it is drawn from a `data:` URL. It is
// self-contained (fonts, logos and the watermark as `data:` URLs, ids unique per picture): a canvas
// refuses to export anything that loaded from elsewhere. Every text in it is escaped.
//
// What never goes in it: peer ids, addresses, a description, a group's name, any key or link, speed,
// or any claim that the model is available now.
import { escapeText } from "../html.js";
import ADV from "./cardfont.js";

// ── the owner's two choices ──
export const WATERMARK_OPACITY = 0.14;   // 0.08 or 0.14 (og-options README, option E, edit 4)
export const SHOW_DOMAIN = true;         // "openhydra.co" under the card, in the 1200×630 version only

const E_NAME_PX = 16.5, E_NAME_MIN = 12.5;
// Palette A with the emerald accent, light (as the samples).
const T = { page: "#ededf0", surface: "#ffffff", sunk: "#f0f0f2", hover: "#eeeef1", ink: "#09090b", ink2: "#52525b",
  line: "#e4e4e7", line2: "#d4d4d8", brand: "#059669", btext: "#047857", bsoft: "#e6f4f0", ok: "#15733b", oksoft: "#dbf1e3",
  info: "#1d5fa8", infosoft: "#dfeaf8" };
const SANS = "Geist", MONO = "Geist Mono";
const SAFE_IMG = /^data:image\/(png|jpeg|webp|gif);base64,[A-Za-z0-9+/=]+$/;
const SAFE_FONT = /^data:font\/woff2;base64,[A-Za-z0-9+/=]+$/;

/** Width in px: the sum of glyph advances (kerning ignored). */
export function tw(s, fam = "geist", wt = 400, size = 16) {
  const m = ADV[fam][String(wt)];
  let w = 0;
  for (const c of s) w += m[c] ?? (fam === "mono" ? 600 : 560);
  return (w / 1000) * size;
}
const n1 = (x) => (Math.round(x * 100) / 100).toString();
const NAME_EXT = /\.(gguf|safetensors|bin|pt|onnx|mlx)$/i;
const CTRL = /[\u0000-\u001f\u007f-\u009f​-‏‪-‮⁦-⁩]/g;
function clean(s, max) { s = String(s || "").replace(CTRL, "").replace(/\s+/g, " ").trim(); return s.length <= max ? s : s.slice(0, max - 1).trimEnd() + "…"; }
function text(x, y, s, size, fill, wt = 400, fam = SANS, anchor = "start", extra = "") {
  return `<text x="${n1(x)}" y="${n1(y)}" font-family="${fam}" font-size="${size}" font-weight="${wt}" fill="${fill}" text-anchor="${anchor}"${extra}>${escapeText(s)}</text>`;
}
const ICONS = {
  ticket: '<path d="M4 7a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v2a2 2 0 0 0 0 4v2a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-2a2 2 0 0 0 0-4zM14 5v14"/>',
  lock: '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
  check: '<path d="m5 12 5 5 9-10"/>',
  globe: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/>',
  key: '<circle cx="8" cy="15" r="4"/><path d="m11 12 9-9M16 7l3 3"/>',
};
function icon(name, x, y, size, color, sw = 1.9) {
  return `<g transform="translate(${n1(x)} ${n1(y)}) scale(${(size / 24).toFixed(4)})" fill="none" stroke="${color}" stroke-width="${n1(sw)}" stroke-linecap="round" stroke-linejoin="round">${ICONS[name]}</g>`;
}
function pill(x, y, label, tone, ic) {
  const [bg, fg] = { "": [T.hover, T.ink2], ok: [T.oksoft, T.ok], info: [T.infosoft, T.info] }[tone];
  const w = 16 + tw(label, "geist", 500, 11.5) + (ic ? 18 : 0);
  let out = `<rect x="${n1(x)}" y="${y}" width="${n1(w)}" height="21" rx="10.5" fill="${bg}"/>`;
  let tx = x + 8;
  if (ic) { out += icon(ic, tx, y + 4, 13, fg, (1.7 * 24) / 13 / 1.55); tx += 18; }
  return [out + text(tx, y + 14.6, label, 11.5, fg, 500), w];
}
// The two-letter family mark when there is no maker logo.
const FAM = { qwen: ["Qw", "#5a4fcf"], gemma: ["Ge", "#2f6fde"], phi: ["Φ", "#0f7a52"], mistral: ["Mi", "#d9661a"], deepseek: ["Ds", "#3557d6"],
  llama: ["Ll", "#0a66c2"], flux: ["Fx", "#2b2b2b"], sd: ["Sd", "#7a3fb5"], wan: ["Wn", "#b0306a"], ace: ["Ac", "#b77a10"], whisper: ["Wh", "#0f8577"] };
const FAM_RX = [[/qwen|qwq/i, "qwen"], [/gemma/i, "gemma"], [/phi/i, "phi"], [/mistral|mixtral|codestral|devstral|dolphin/i, "mistral"], [/deepseek/i, "deepseek"],
  [/llama/i, "llama"], [/flux/i, "flux"], [/sdxl|stable|(^|[^a-z])sd($|[^a-z])/i, "sd"], [/wan/i, "wan"], [/ace-?step/i, "ace"], [/whisper/i, "whisper"]];
export function famOf(name) { for (const [rx, f] of FAM_RX) if (rx.test(name)) return FAM[f]; return ["M", null]; }

/**
 * A card's date as the app shows it: this computer's own day and locale ("Jan 8, 2027" here), with
 * the year always (`alwaysYear`) or only when it isn't this year. My cards, the share sheet and the
 * picture all use this one, so the picture never shows a different day than the app.
 */
export function cardDate(ms, alwaysYear = true) {
  const d = new Date(Number(ms)); if (isNaN(d.getTime())) return null;
  const o = { day: "numeric", month: "short" };
  if (alwaysYear || d.getFullYear() !== new Date().getFullYear()) o.year = "numeric";
  return d.toLocaleDateString(undefined, o);
}
/** The picture's expiry wording: the app's own date, always with the year. */
export const expiryWords = (ms) => cardDate(ms, true);

/**
 * What the picture may show for a card. `extra.name` (the name as shown), `extra.priceWords`, `extra.logo`
 * (a maker logo as a checked `data:` URL), `extra.signed` (this app checked the card itself),
 * `extra.privateNetwork` (made in a private deployment: a public card there reaches only that network). A card
 * marked uncensored or adult gets the general picture, as on the website (no name, maker or price).
 * Nothing else of the card is read: no peer ids, addresses, keys, group key or name, or links.
 */
export function cardFacts(card, extra = {}) {
  const c = card || {};
  if (c.aup_flags?.uncensored || c.aup_flags?.nsfw) return { generic: true };
  const reach = c.holder_key ? "holder" : c.swarm_public_key ? "group" : extra.privateNetwork === true ? "network" : "public";
  return {
    name: extra.name || String(c.model_id || ""),
    reach,
    signed: extra.signed === true,
    priceWords: reach === "group" ? null : extra.priceWords || null,
    expiresWords: Number(c.expires_at) > 0 ? expiryWords(c.expires_at) : null,
    logo: extra.logo && SAFE_IMG.test(extra.logo) ? extra.logo : null,
  };
}

let uidSeq = 0;
/**
 * The card in app CSS px, origin top-left: [svg body, width, height, pill rows]. `img.watermark`: the
 * ink logo as a `data:` URL (left out when it isn't one).
 */
function card(f, img, W_, wm, uid) {
  const gen = !!f.generic, topH = 13 + 26 + 11;
  let items;
  if (gen) items = [["Model card", "", "ticket"]];
  else {
    items = [f.reach === "group" ? ["Private: a group", "info", "lock"] : f.reach === "holder" ? ["Only with this card", "", "key"] : f.reach === "network" ? ["Private network only", "info", "lock"] : ["Public", "", "globe"]];
    if (f.signed) items.push(["Signed card", "ok", "check"]);
    if (f.reach !== "group" && f.priceWords) items.push([f.priceWords, "", null]);
  }
  const inner = W_ - 28, rows = []; let cur = [], cw = 0;
  for (const it of items) {
    const w = 16 + tw(it[0], "geist", 500, 11.5) + (it[2] ? 18 : 0);
    if (cur.length && cw + 6 + w > inner) { rows.push(cur); cur = []; cw = 0; }
    cur.push(it); cw += (cw ? 6 : 0) + w;
  }
  rows.push(cur);
  const pillsH = rows.length * 21 + (rows.length - 1) * 6, lineH = 18;
  const bodyH = 11 + pillsH + 7 + lineH + 12, ftH = 1 + 8 + 27 + 8;
  const H_ = 1 + topH + 1 + bodyH + ftH + 1, notchY = 1 + topH + 0.5;
  let out = `<defs><mask id="nm${uid}" maskUnits="userSpaceOnUse" x="-20" y="-20" width="${W_ + 40}" height="${H_ + 40}">`
    + `<rect x="-20" y="-20" width="${W_ + 40}" height="${H_ + 40}" fill="#fff"/>`
    + `<circle cx="-1" cy="${notchY}" r="7" fill="#000"/><circle cx="${W_ + 1}" cy="${notchY}" r="7" fill="#000"/></mask>`
    + `<clipPath id="cc${uid}"><rect x="0" y="0" width="${W_}" height="${H_}" rx="16"/></clipPath>`
    + `<linearGradient id="tg${uid}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="${T.bsoft}"/><stop offset=".7" stop-color="${T.bsoft}" stop-opacity="0"/></linearGradient>`
    + `<pattern id="td${uid}" width="9" height="9" patternUnits="userSpaceOnUse"><circle cx="4.5" cy="4.5" r="1.1" fill="#09090b" fill-opacity=".05"/></pattern>`
    + (f.logo ? `<clipPath id="mk${uid}"><rect x="14" y="14" width="26" height="26" rx="7"/></clipPath>` : "") + `</defs>`;
  out += `<g mask="url(#nm${uid})"><g clip-path="url(#cc${uid})"><rect x="0" y="0" width="${W_}" height="${H_}" fill="${T.surface}"/>`;
  out += `<rect x="0" y="0" width="${W_}" height="${topH + 1}" fill="url(#tg${uid})"/><rect x="0" y="0" width="${W_}" height="${topH + 1}" fill="url(#td${uid})"/>`;
  const fy = H_ - ftH;
  out += `<rect x="0" y="${fy}" width="${W_}" height="${ftH}" fill="${T.sunk}"/><rect x="0" y="${fy}" width="${W_}" height="1" fill="${T.line}"/>`;
  const by0 = 1 + topH + 1, wh = 62, wlw = (wh * 300) / 363;
  if (img.watermark && SAFE_IMG.test(img.watermark)) out += `<g opacity="${wm}"><image x="${n1(W_ - 14 - wlw + 2)}" y="${n1(by0 + (bodyH - wh) / 2)}" width="${n1(wlw)}" height="${wh}" href="${img.watermark}"/></g>`;
  out += `</g><rect x="0.5" y="0.5" width="${W_ - 1}" height="${H_ - 1}" rx="15.5" fill="none" stroke="${T.brand}" stroke-width="1"/></g>`;
  out += `<g clip-path="url(#cc${uid})"><circle cx="-1" cy="${notchY}" r="7" fill="none" stroke="${T.line2}" stroke-width="1"/><circle cx="${W_ + 1}" cy="${notchY}" r="7" fill="none" stroke="${T.line2}" stroke-width="1"/></g>`;
  out += `<path d="M7 ${notchY}H${W_ - 7}" stroke="${T.line2}" stroke-width="1" stroke-dasharray="3 3"/>`;
  const lx = 14, ly = 14;
  if (gen) {
    out += `<rect x="${lx + 0.5}" y="${ly + 0.5}" width="25" height="25" rx="6.5" fill="${T.bsoft}" stroke="#a0d7c6" stroke-width="1"/>` + icon("ticket", lx + 5, ly + 5, 16, T.btext, 1.7);
  } else if (f.logo) {
    out += `<rect x="${lx}" y="${ly}" width="26" height="26" rx="7" fill="#ffffff"/>`
      + `<image x="${lx}" y="${ly}" width="26" height="26" preserveAspectRatio="xMidYMid slice" clip-path="url(#mk${uid})" href="${f.logo}"/>`
      + `<rect x="${lx + 0.5}" y="${ly + 0.5}" width="25" height="25" rx="6.5" fill="none" stroke="${T.line}" stroke-width="1"/>`;
  } else {
    const [letters, col] = famOf(f.name);
    out += `<rect x="${lx}" y="${ly}" width="26" height="26" rx="7" fill="${col || T.ink}"/>` + text(lx + 13, ly + 13 + 3.8, letters, 10.5, "#ffffff", 500, MONO, "middle");
  }
  const nx = lx + 26 + 10, avail = W_ - 14 - 16 - 10 - nx, cy = ly + 13;
  if (gen) out += text(nx, cy + E_NAME_PX * 0.36, "A shared model", E_NAME_PX, T.ink, 600);
  else {
    // A long name shrinks to 12.5 px, then is cut with "…".
    let n = clean(f.name, 80).replace(NAME_EXT, ""), size = E_NAME_PX;
    while (tw(n, "mono", 500, size) > avail && size > E_NAME_MIN) size = Math.round((size - 0.5) * 10) / 10;
    if (tw(n, "mono", 500, size) > avail) {
      while (n && tw(n + "…", "mono", 500, size) > avail) n = n.slice(0, -1);
      n = n.replace(/[-_.:/ ]+$/, "") + "…";
    }
    out += text(nx, cy + size * 0.36, n, size, T.ink, 500, MONO);
  }
  out += icon("ticket", W_ - 14 - 16, cy - 8, 16, T.ink, 1.7);
  let y = by0 + 11;
  for (const r of rows) { let x = 14; for (const it of r) { const [sv, w] = pill(x, y, it[0], it[1], it[2]); out += sv; x += w + 6; } y += 27; }
  y = y - 6 + 7;
  const line = gen ? "open the link to check it" : f.expiresWords ? "expires " + f.expiresWords : "no expiry date";
  out += text(14, y + 13.4, line, 12.5, T.ink2, 400);
  out += text(W_ / 2, fy + 1 + 8 + 13.5 + 4.4, "Use it on OpenHydra", 12.5, T.ink, 500, SANS, "middle");
  return [out, W_, H_, rows.length];
}
/** The fonts, embedded (only `data:` URLs are used: anything else is left out). */
function fontStyle(fonts = {}) {
  const ff = [];
  if (fonts.sans && SAFE_FONT.test(fonts.sans)) ff.push(`@font-face{font-family:"Geist";src:url(${fonts.sans}) format("woff2");font-weight:100 900}`);
  if (fonts.mono && SAFE_FONT.test(fonts.mono)) ff.push(`@font-face{font-family:"Geist Mono";src:url(${fonts.mono}) format("woff2");font-weight:100 900}`);
  return ff.length ? `<style>${ff.join("")}</style>` : "";
}
/** The card on its own, 325 app px wide with a 4 px margin, transparent around it: { svg, width, height }. */
export function cardSvg(f, { img = {}, fonts = {}, width = 325, wm = WATERMARK_OPACITY } = {}) {
  const uid = "p" + ++uidSeq;
  const [c, cw, ch] = card(f, img, width, wm, uid);
  const W = cw + 8, H = ch + 8;
  return { svg: `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><title>OpenHydra model card</title>${fontStyle(fonts)}<g transform="translate(4 4)">${c}</g></svg>`, width: W, height: H };
}
/** The 1200×630 version: the card 600 px wide, centred on paper, "openhydra.co" under it when `domain`. */
export function ogSvg(f, { img = {}, fonts = {}, domain = SHOW_DOMAIN, wm = WATERMARK_OPACITY, cardW = 280 } = {}) {
  const uid = "o" + ++uidSeq, W = 1200, H = 630;
  const [c, cw, ch] = card(f, img, cardW, wm, uid);
  const sc = 600 / cardW, dsz = 30, total = ch * sc + (domain ? 22 + dsz : 0), y0 = (H - total) / 2, x0 = (W - cw * sc) / 2;
  let body = `<rect width="${W}" height="${H}" fill="${T.page}"/><g transform="translate(${n1(x0)} ${n1(y0)}) scale(${sc.toFixed(4)})"><g filter="url(#sh${uid})">${c}</g></g>`;
  if (domain) body += text(W / 2, y0 + ch * sc + 22 + dsz * 0.78, "openhydra.co", dsz, T.ink2, 600, SANS, "middle", ' letter-spacing="-0.3"');
  body += `<rect x="0.5" y="0.5" width="${W - 1}" height="${H - 1}" fill="none" stroke="#d4d4d8" stroke-width="1"/>`;
  return { svg: `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><title>OpenHydra model card</title>${fontStyle(fonts)}`
    + `<defs><filter id="sh${uid}" x="-20%" y="-20%" width="140%" height="160%"><feDropShadow dx="0" dy="6" stdDeviation="8" flood-color="#09090b" flood-opacity=".22"/></filter></defs>${body}</svg>`, width: W, height: H };
}

// ── to PNG, in the page ──
// What drawing needs, replaceable in tests (there is no canvas in Node).
//   assets: the two fonts and the watermark as data: URLs. They are built into the app (Vite's
//   ?inline, each in its own lazy chunk, loaded only when a picture is drawn): the app's content
//   policy refuses any fetch of its own files (connect-src has no 'self'), so nothing is fetched.
//   (Copies of public/fonts and public/logo-ink.png in ./assets: Vite won't import from public/.)
export const pngDeps = {
  canvas: () => (typeof document !== "undefined" && document.createElement ? document.createElement("canvas") : null),
  image: () => (typeof Image !== "undefined" ? new Image() : null),
  assets: async () => {
    const [sans, mono, wm] = await Promise.all([import("./assets/Geist-Variable.woff2?inline"), import("./assets/GeistMono-Variable.woff2?inline"), import("./assets/logo-ink.png?inline")]);
    return { sans: sans.default, mono: mono.default, watermark: wm.default };
  },
};
// Why a picture couldn't be drawn, for whoever reads the console (the person sees one plain sentence):
// "assets" (the fonts or watermark didn't load), "decode" (the picture didn't decode), "export" (the
// canvas refused to draw or export it).
const LOG = "[card picture]";
function failed(stage, why) {
  try { console.warn(`${LOG} ${stage}: ${why && why.message ? why.message : String(why)}`); } catch { /* no console */ }
  return Object.assign(new String("The picture couldn't be drawn on this computer."), { stage });
}
const toB64 = (bytes) => { let s = ""; const a = new Uint8Array(bytes); for (let i = 0; i < a.length; i += 0x8000) s += String.fromCharCode(...a.subarray(i, i + 0x8000)); return btoa(s); };
const assets = { fonts: null, watermark: null };
/** The app's own bundled fonts and the watermark, as `data:` URLs (loaded once). Throws, with its stage, when they don't load. */
export async function loadAssets() {
  if (!assets.fonts) {
    let a;
    try { a = await pngDeps.assets(); } catch (e) { throw failed("assets", e); }
    if (!a || !SAFE_FONT.test(a.sans || "") || !SAFE_FONT.test(a.mono || "") || !SAFE_IMG.test(a.watermark || "")) throw failed("assets", "a font or the watermark isn't a data: URL of the expected type");
    assets.fonts = { sans: a.sans, mono: a.mono }; assets.watermark = a.watermark;
  }
  return { fonts: assets.fonts, img: { watermark: assets.watermark } };
}
/** For tests: forget the assets read. */
export function forgetAssets() { assets.fonts = null; assets.watermark = null; }
/**
 * Draw `svg` (width×height) at 2× and give the PNG as a Blob. Throws a plain sentence when it can't
 * (no canvas, the picture didn't decode, or the canvas refused to export it).
 */
export async function renderPng(svg, width, height, scale = 2) {
  const canvas = pngDeps.canvas(), img = pngDeps.image();
  const ctx = canvas && canvas.getContext ? canvas.getContext("2d") : null;
  if (!ctx || !img) throw failed("export", "no canvas");
  img.src = "data:image/svg+xml;base64," + toB64(new TextEncoder().encode(svg));
  try { await img.decode(); } catch (e) { throw failed("decode", e); }   // the fonts must be in before it is drawn
  canvas.width = Math.round(width * scale); canvas.height = Math.round(height * scale);
  try {
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    return await new Promise((res, rej) => { try { canvas.toBlob((b) => (b ? res(b) : rej(new Error("the canvas gave no picture"))), "image/png"); } catch (e) { rej(e); } });
  } catch (e) { throw failed("export", e); }   // a tainted canvas refuses to export
}
