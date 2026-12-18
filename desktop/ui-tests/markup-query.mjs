// A small reader of the app's rendered markup, for tests without a browser: parses it into elements
// and finds them with a CSS selector, as the page's own querySelector would. It reads only what the
// guides' steps use (nudges.js): tag names, #id, .class, [attr], [attr="v"], [attr^="v"], descendants
// (a space) and lists (a comma). Anything else throws, so a step can't name a target this can't check.
const VOID = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"]);
const ENT = { "&quot;": '"', "&#39;": "'", "&#x27;": "'", "&amp;": "&", "&lt;": "<", "&gt;": ">" };
const unent = (v) => v.replace(/&(quot|#39|#x27|amp|lt|gt);/g, (m) => ENT[m]);

/** The elements of `markup`, in document order: { tag, attrs: Map, parent }. */
export function parseMarkup(markup) {
  const out = [], stack = [];
  const re = /<!--[\s\S]*?-->|<(\/?)([a-zA-Z][\w-]*)((?:\s+[^\s=>/]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+))?)*)\s*(\/?)>/g;
  let m;
  while ((m = re.exec(markup))) {
    if (!m[2]) continue;
    const tag = m[2].toLowerCase();
    if (m[1]) {   // a closing tag: back to its element
      const i = stack.map((e) => e.tag).lastIndexOf(tag);
      if (i >= 0) stack.length = i;
      continue;
    }
    const attrs = new Map(), ar = /([^\s=>/]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?/g;
    let a;
    while ((a = ar.exec(m[3] || ""))) attrs.set(a[1].toLowerCase(), unent(a[2] ?? a[3] ?? a[4] ?? ""));
    const el = { tag, attrs, parent: stack[stack.length - 1] || null };
    out.push(el);
    if (!m[4] && !VOID.has(tag)) stack.push(el);
  }
  return out;
}

function splitTop(s, sep) {
  const parts = []; let cur = "", q = "", br = 0;
  for (const ch of s) {
    if (q) { cur += ch; if (ch === q) q = ""; continue; }
    if (ch === '"' || ch === "'") { q = ch; cur += ch; continue; }
    if (ch === "[") br++; else if (ch === "]") br--;
    if (br === 0 && (sep === " " ? /\s/.test(ch) : ch === sep)) { if (cur.trim()) parts.push(cur.trim()); cur = ""; continue; }
    cur += ch;
  }
  if (cur.trim()) parts.push(cur.trim());
  return parts;
}
function compound(s) {
  const tests = []; let i = 0;
  const tag = /^[a-zA-Z][\w-]*/.exec(s);
  if (tag) { tests.push((e) => e.tag === tag[0].toLowerCase()); i = tag[0].length; }
  while (i < s.length) {
    const rest = s.slice(i);
    let m;
    if ((m = /^\.([\w-]+)/.exec(rest))) { const c = m[1]; tests.push((e) => (e.attrs.get("class") || "").split(/\s+/).includes(c)); }
    else if ((m = /^#([\w-]+)/.exec(rest))) { const id = m[1]; tests.push((e) => e.attrs.get("id") === id); }
    else if ((m = /^\[([\w-]+)(?:(\^?=)"([^"]*)")?\]/.exec(rest))) {
      const [, k, op, v] = m;
      tests.push((e) => e.attrs.has(k) && (!op || (op === "=" ? e.attrs.get(k) === v : e.attrs.get(k).startsWith(v))));
    } else throw new Error(`markup-query can't read "${rest}" in "${s}"`);
    i += m[0].length;
  }
  return (e) => tests.every((t) => t(e));
}
function matcher(sel) {
  const lists = splitTop(sel, ",").map((one) => splitTop(one, " ").map(compound));
  return (el) => lists.some((parts) => {
    if (!parts[parts.length - 1](el)) return false;
    let k = parts.length - 2, p = el.parent;
    while (k >= 0 && p) { if (parts[k](p)) k--; p = p.parent; }
    return k < 0;
  });
}
/** Every element of `markup` (a string, or parseMarkup's list) that `sel` matches. */
export function queryAll(markup, sel) {
  const els = typeof markup === "string" ? parseMarkup(markup) : markup, f = matcher(sel);
  return els.filter(f);
}
/** The first element `sel` matches, or null. */
export const query = (markup, sel) => queryAll(markup, sel)[0] || null;
