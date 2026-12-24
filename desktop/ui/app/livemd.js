// The text of an answer while it streams, drawn as it will look when it is complete: the same
// markdown renderer (escape-first, ../markdown.js) and the same elements as a finished answer
// (s-chat.js, aiBody), so nothing jumps or changes style when the last word arrives.
//
// Two things a finished answer doesn't need:
// - The last line is unfinished. `settleTail` closes what is open there ("**bol" is drawn bold) and
//   holds back what can't be read yet (a lone "**", "- " or "```py"), so raw marks don't flash by.
//   It only ever adds or removes markdown marks in the source text; the renderer still escapes it all.
// - It is drawn on every frame. `LiveText` keeps the blocks that can't change any more, so only the
//   last one is drawn again, however long the answer is.
import { html } from "../html.js";
import { renderMarkdownMarkup, parseFences } from "../markdown.js";
import { hl } from "../text.js";

const FENCE = /^ {0,3}(`{3,}|~{3,})/;
/** The fence open after `line`, given the one open before it (null: none). The rules of parseFences. */
function fenceAfter(line, open) {
  if (open) {
    const c = /^ {0,3}(`{3,}|~{3,})\s*$/.exec(line);
    return c && c[1][0] === open[0] && c[1].length >= open.length ? null : open;
  }
  const o = FENCE.exec(line);
  if (!o) return null;
  return o[1][0] === "`" && line.slice(o[0].length).includes("`") ? null : o[1];   // ```a``` is inline code
}

/**
 * How much of `text`, from `from` (itself such a place), is made of whole blocks: the end of the last
 * blank line or closing fence outside any code. What comes before never changes as more text arrives,
 * and draws the same on its own (the renderer ends every block at a blank line).
 */
export function stableEnd(text, from = 0) {
  let at = from, end = from, open = null;
  for (;;) {
    const nl = text.indexOf("\n", at);
    if (nl < 0) return end;
    const line = text.slice(at, nl).replace(/\r$/, ""), was = open;
    open = fenceAfter(line, open);
    at = nl + 1;
    if (!open && (was || !line.trim())) end = at;
  }
}

// ── the unfinished last line ──
// Only marks so far ("**", "##", "-", "|--", "``", "1."): it isn't clear yet what they start.
const ONLY_MARKS = /^(?:[\s\-*_`~#>|+=:]*|\s*\d{1,9}[.)]\s*)$/;
// The start of a list item, quote or heading, which the inline marks come after.
const LEAD = /^(?:\s*>\s?)*\s*(?:(?:[-*+]|\d{1,9}[.)])\s+|#{1,6}\s+)?/;
const SEP = /^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$/;
const columns = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").length;

/** A link or picture that is still arriving, as its text alone. */
function openLink(s) {
  // "[the do" and "[the docs]", at the very end: likely a link (arr[0] and f[i] are not).
  const b = s.lastIndexOf("[");
  if (b >= 0 && (b === 0 || /[\s(!]/.test(s[b - 1])) && s.length - b <= 500) {
    const close = s.indexOf("]", b);
    if (close < 0) return s.slice(0, b) + s.slice(b + 1);
    if (close === s.length - 1) return s.slice(0, b) + s.slice(b + 1, -1);
  }
  const k = s.lastIndexOf("](");
  if (k < 0) return s;
  const open = s.lastIndexOf("[", k - 1);
  if (open < 0 || s.slice(open + 1, k).includes("]")) return s;
  const url = s.slice(k + 2);
  if (!/^data:/i.test(url) && (url.length > 2400 || /\s(?!")/.test(url.replace(/\s+"[^"]*"?$/, "")))) return s;   // not a link's address
  let depth = 0;
  for (const c of url) { if (c === "(") depth++; else if (c === ")" && depth-- === 0) return s; }
  return s.slice(0, open) + s.slice(open + 1, k);
}

/** One line's inline marks, with what is open at its end closed, as inline() in ../markdown.js reads them. */
function closeInline(s) {
  // Code first: nothing inside it is a mark. Finished spans are blanked out, not removed, so that
  // positions stay those of `s`.
  const blank = (m) => "\u0001".repeat(m.length);
  // An open "``" is looked for before single ones are paired: a "`" inside it is text.
  const mask = (x) => {
    const d = x.replace(/``(?!`) ?(?:[^`\n]|`(?!`)){1,1000}? ?``(?!`)/g, blank);
    const two = /(?:^|[^`])``(?!`)/.exec(d), at = two ? two.index + two[0].length - 2 : d.length;
    return d.slice(0, at).replace(/`[^`\n]{1,2000}`/g, blank) + d.slice(at);
  };
  let t = mask(s), code = "";
  const tick = t.indexOf("`");
  if (tick >= 0) {
    const run = /^`+/.exec(t.slice(tick))[0];
    const inside = s.slice(tick + run.length);
    if (!inside.trim()) { s = s.slice(0, tick); t = t.slice(0, tick); }
    else if (run.length <= 2) {
      // "``a`" may be waiting for its second closing backtick.
      code = run.length === 2 && inside.endsWith("`") ? "`" : run;
      t = t.slice(0, tick) + blank(s.slice(tick));
    }
  }
  if (!code) {
    const cut = openLink(s);
    if (cut !== s) { s = cut; t = mask(s); }
    // Marks at the very end, opened but with nothing in them yet ("see **", "a _").
    const dangling = /(^|[\s([{"'“‘—–-])(\*{1,3}|_{1,3}|~{1,2})$/.exec(t);
    if (dangling) { s = s.slice(0, s.length - dangling[2].length); t = t.slice(0, s.length); }
  }
  // A link's address holds no marks.
  t = t.replace(/\]\([^)\s]{0,2048}\)/g, blank);
  // Finished pairs, then what is left open: the innermost is closed first.
  t = t.replace(/\*\*(?=\S)[^*\n]+?\*\*/g, blank).replace(/__(?=\S)[^_\n]+?__/g, blank).replace(/~~(?=\S)[^~\n]+?~~/g, blank)
    .replace(/(^|[^*\w])(\*(?=\S)[^*\n]+?\*)(?!\w)/g, (m, a, b) => a + blank(b)).replace(/(^|[^_\w])(_(?=\S)[^_\n]+?_)(?!\w)/g, (m, a, b) => a + blank(b));
  const open = [];
  for (const [c, two] of [["*", "**"], ["_", "__"], ["~", "~~"]]) {
    const e = "\\" + c;
    // The opener follows a space or punctuation (2**3 and snake__case are not one).
    const d = new RegExp(`(^|[^\\w${e}])${e}${e}(?=[^\\s${e}])[^${e}\\n]*(${e}?)$`).exec(t);
    if (d) { open.push([d.index + d[1].length, d[2] ? c : two]); continue; }
    const one = c !== "~" && new RegExp(`(^|[^\\w${e}])${e}(?=[^\\s${e}])[^${e}\\n]*$`).exec(t);
    if (one) open.push([one.index + one[1].length, c]);
  }
  open.sort((a, b) => b[0] - a[0]);
  return s + code + open.map((o) => o[1]).join("");
}

/** The last, unfinished block of an answer as text the renderer can draw without showing raw marks.
 *  `more`: something comes before it (a number alone may then be a list's next one, not the answer). */
export function settleTail(tail, more = false) {
  const lines = tail.replace(/\r\n?/g, "\n").split("\n");
  let fence = null;
  for (let i = 0; i < lines.length - 1; i++) fence = fenceAfter(lines[i], fence);
  let last = lines.pop();
  if (fence) {
    // In code, everything is text, except what may be the start of the closing fence.
    if (!new RegExp("^ {0,3}\\" + fence[0] + "+\\s*$").test(last)) lines.push(last);
    return lines.join("\n");
  }
  if (FENCE.test(last)) return lines.join("\n");   // its language is still arriving
  const before = lines[lines.length - 1] ?? "";
  const isRow = (l) => /^\s*\|/.test(l);
  if (isRow(last) && !lines.some((l) => SEP.test(l) && l.includes("|"))) {
    // The top of a table: held back until the line under the headings says it is one.
    if (!isRow(before)) return lines.join("\n");
    if (SEP.test(last) && columns(last) === columns(before)) return [...lines, last].join("\n");
    if (ONLY_MARKS.test(last)) return lines.slice(0, -1).join("\n");
  }
  if (ONLY_MARKS.test(last) || ((more || lines.length) && /^\s*\d{1,3}$/.test(last))) return lines.join("\n");
  const lead = LEAD.exec(last)[0];
  return [...lines, lead + closeInline(last.slice(lead.length))].join("\n");
}

// ── drawing ──
/** Blocks of an answer, in the elements a finished one uses. `open`: its last code is still arriving. */
function blocks(text, open) {
  const parts = parseFences(text);
  return parts.map((p, i) => (p.code != null
    // Coloured once the code is complete: colouring reads all of it again each time.
    ? html`<div class="codew"><div class="row nw xs dim" style="padding:0 2px 3px"><span>${p.lang}</span></div><code class="code">${open && i === parts.length - 1 ? p.code : hl(p.code)}</code></div>`
    : html`<div class="md"><div>${renderMarkdownMarkup(p.prose)}</div></div>`));
}

/** One streaming answer. `read(text)` takes all of it so far and says what to draw. */
export class LiveText {
  constructor() { this.reset(); }
  reset() { this.src = ""; this.done = []; this.gen = (this.gen || 0) + 1; }
  /** → { done: markup of the blocks that won't change, tail: markup of the last one, gen }. A new
   *  `gen` means the text isn't a continuation (its start turned out to be reasoning): draw it all. */
  read(text) {
    if (!text.startsWith(this.src)) this.reset();
    const end = stableEnd(text, this.src.length);
    if (end > this.src.length) {
      this.done.push(html`${blocks(text.slice(this.src.length, end), false)}`);
      this.src = text.slice(0, end);
    }
    return { done: this.done, tail: html`${blocks(settleTail(text.slice(end), end > 0), true)}`, gen: this.gen };
  }
}
