// The text of an answer while it streams (ui/app/livemd.js), and following its end (chats.js).
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { markupString as str } from "../ui/html.js";
import { renderMarkdown, parseFences } from "../ui/markdown.js";
const { LiveText, settleTail, stableEnd } = await import("../ui/app/livemd.js");
const chats = await import("../ui/app/chats.js");
const s_chat = readFileSync(new URL("../ui/app/s-chat.js", import.meta.url), "utf8");

const draw = (t, live = new LiveText()) => { const p = live.read(t); return p.done.map(str).join("") + str(p.tail); };
const seen = (h) => h.replace(/<[^>]*>/g, "").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, "&").replace(/\s+/g, "");
const finished = (t) => parseFences(t).map((p) => (p.code != null ? `<i>${p.lang}</i>${p.code.replace(/&/g, "&amp;").replace(/</g, "&lt;")}` : renderMarkdown(p.prose))).join("");

const ANSWER = `Open-weight models are models whose *trained* weights anyone can download. That matters.

**1. You control where your data goes.** A model that runs on your own device doesn't send it.

**2. Nobody can take it away.** It can't be __changed__, priced up, or ~~switched off~~ under you.

## What to try

- **Small:** \`qwen3\` with \`\`a \`b\` c\`\` in it
- _Medium_ sizes, and 2 * 3 * 4 = 24
* snake_case_names stay, and so does 2**3
  - nested items too

1. First [the docs](https://openhydra.co/docs "The docs") and [wiki](https://en.wikipedia.org/wiki/Rust_(language)).
2. Then **bold with \`code\`** and **bold with _both_** of them

> A quote with **bold** in it
> on two lines

| Engine | Port |
|---|:---:|
| **Ollama** | 11434 |
| \`vLLM\` | 8000 |

---

\`\`\`python
# not a heading
def f(a, *args, **kw):
    return a ** 2  # \`x\`

print(f(3))
\`\`\`

~~~
plain **text**
~~~

That is all: **done**.`;

test("at every character, what shows is the beginning of the finished answer", () => {
  const all = seen(finished(ANSWER)), live = new LiveText();
  for (let i = 1; i <= ANSWER.length; i++) {
    const t = ANSWER.slice(0, i).trim(), now = seen(draw(t, live));
    assert.ok(all.startsWith(now), `after ${JSON.stringify(ANSWER.slice(Math.max(0, i - 40), i))} it showed …${now.slice(-40)}`);
  }
  assert.equal(seen(draw(ANSWER, live)), all, "and the last one is all of it");
  assert.equal(live.gen, 1, "drawn as one continuing answer");
});

test("bold, italic, code, and headings are styled before they are complete", () => {
  const md = (t) => draw(t).replace(/^<div class="md"><div>|<\/div><\/div>$/g, "");
  assert.equal(md("**1. You control wh"), "<p><strong>1. You control wh</strong></p>");
  assert.equal(md("**bold*"), "<p><strong>bold</strong></p>");
  assert.equal(md("see **"), "<p>see</p>");
  assert.equal(md("an *asi"), "<p>an <em>asi</em></p>");
  assert.equal(md("**bold _bo"), "<p><strong>bold <em>bo</em></strong></p>");
  assert.equal(md("run `npm i"), "<p>run <code>npm i</code></p>");
  assert.equal(md("## Wha"), "<h4>Wha</h4>");
  assert.equal(md("- **Sma"), "<ul><li><strong>Sma</strong></li></ul>");
  assert.equal(md("see [the docs](https://exa"), "<p>see the docs</p>");
  assert.equal(md("| a | b |\n|--"), "", "a table waits for the line under its headings");
  assert.match(md("| a | b |\n|---|---|\n| **x"), /<td><strong>x<\/strong><\/td><td><\/td>/);
});

test("plain text with these characters stays as it is", () => {
  for (const t of ["2 * 3 * 4", "a_b_c", "2**3 is 8", "f(x)[0]", "42", "C# and F#", "it's 5 > 3", "~5 minutes"]) assert.equal(seen(draw(t)), t.replace(/\s/g, ""), t);
  assert.equal(seen(draw("Two steps:\n\n1")), "Twosteps:", "a number may be a list's next one");
});

test("code: the fence's language and closing marks don't flash, and its text is never markdown", () => {
  assert.equal(draw("```py"), "");
  const open = draw("```python\n# a **b**\n``");
  assert.match(open, /<span>python<\/span>/); assert.match(open, /# a \*\*b\*\*\n<\/code>/);
  assert.doesNotMatch(open, /<strong>|``/);
});

test("the live elements are those of a finished answer", () => {
  // Same wrappers as aiBody/proseMarkup in s-chat.js, or the text would move when the answer ends.
  assert.ok(s_chat.includes('html`<div class="md">${out}</div>`') && s_chat.includes("html`<div>${renderMarkdownMarkup(buf)}</div>`"));
  assert.ok(s_chat.includes('<div class="codew"><div class="row nw xs dim" style="padding:0 2px 3px"><span>${part.lang}</span></div><code class="code">'));
  assert.equal(draw("Hello **you**"), `<div class="md"><div>${renderMarkdown("Hello **you**")}</div></div>`);
});

test("finished blocks are drawn once, and drawing them alone is the same as drawing the whole", () => {
  const live = new LiveText();
  live.read("one\n\ntwo\n\nthr"); const first = live.done[0];
  live.read("one\n\ntwo\n\nthree\n\nfour"); assert.equal(live.done[0], first); assert.equal(live.done.length, 2);
  // A blank line inside code is not the end of a block.
  assert.equal(stableEnd("a\n\n```\nx\n\ny\n"), 3);
  assert.equal(stableEnd("```\nx\n\ny\n```\nz"), 13);
  assert.equal(stableEnd("```a``` b\n\nc"), 11, "inline code in three backticks opens nothing");
  // The start turned out to be the model's reasoning: drawn afresh.
  const g = live.gen; assert.equal(seen(draw("The answer", live)), "Theanswer"); assert.equal(live.gen, g + 1);
});

test("nothing a peer sends becomes a tag, at any point of the stream", () => {
  const bits = ["<img src=x onerror=alert(1)>", "<script>", "**", "*", "_", "__", "`", "``", "```", "~~", "[", "](", ")", "](javascript:alert(1))", "](https://a.b", '"', "' onclick='", "\n", "\n\n", "|", "|--|", "> ", "# ", "- ", "1. ", " ", "a", "\u0000", "\u0001", "&lt;", "\\"];
  let r = 7; const rnd = (n) => (r = (r * 1103515245 + 12345) & 0x7fffffff) % n;
  const allowed = /<\/?(?:p|br|strong|em|del|code|h[3-6]|ul|ol|li|blockquote|table|thead|tbody|tr|th|td|hr)>|<ol start="\d+">|<a href="(?:https?:\/\/|mailto:)[^"<>]*"(?: title="[^"<>]*")? target="_blank" rel="noopener noreferrer">|<\/a>|<\/?div>|<div class="(?:md|codew)">|<div class="row nw xs dim" style="padding:0 2px 3px">|<\/?span>|<span class="tk-[a-z]+">|<code class="code">/g;
  for (let k = 0; k < 1500; k++) {
    const live = new LiveText(); let t = "";
    for (let i = 0; i < 14; i++) { t += bits[rnd(bits.length)]; const h = draw(t.trim(), live); assert.doesNotMatch(h.replace(allowed, ""), /[<>]/, JSON.stringify(t)); }
  }
});

test("a long answer stays quick to draw, and hostile ones too", () => {
  const live = new LiveText(), para = "**%. Point.** Some *text* with `code` and a [link](https://a.b/c).\n\n";
  let t = "", worst = 0; const t0 = performance.now();
  for (let i = 0; i < 1500; i++) { t += para; const a = performance.now(); live.read(t.trim()); worst = Math.max(worst, performance.now() - a); }
  assert.ok(performance.now() - t0 < 3000, `1500 steps took ${Math.round(performance.now() - t0)} ms (worst ${worst.toFixed(1)})`);
  for (const s of ["[".repeat(1e5), "[a](".repeat(25000), "**a ".repeat(25000), "`".repeat(1e5), "_x ".repeat(30000), "*".repeat(1e5), "a](" + "(".repeat(1e5), "~~a".repeat(3e4), " ".repeat(1e5) + "x", "|".repeat(1e5), "|--".repeat(3e4), "> ".repeat(5e4), "``a`".repeat(25000)]) {
    const a = performance.now(); settleTail(s); const ms = performance.now() - a;
    assert.ok(ms < 500, `${JSON.stringify(s.slice(0, 12))}… took ${Math.round(ms)} ms`);
  }
});

test("the thread follows the text until the reader scrolls up, and again once back at the end", () => {
  const box = (top, height = 2000, view = 500) => ({ scrollTop: top, scrollHeight: height, clientHeight: view });
  const start = chats.readerAt(box(1500), null); assert.deepEqual(start, { top: 1500, end: true });
  const little = chats.readerAt(box(1480), start);
  assert.equal(little.end, false, "a small scroll up lets go");
  assert.equal(chats.readerAt(box(1480), little).end, false, "and the next paint doesn't take it up again");
  assert.equal(chats.readerAt(box(1500, 2000, 400), start).end, true, "a smaller window doesn't");
  const up = chats.readerAt(box(900), start);
  assert.equal(chats.readerAt(box(900, 2600), up).end, false, "more text doesn't pull the reader down");
  assert.equal(chats.readerAt(box(2090, 2600), up).end, true, "back at the end");
  assert.equal(chats.readerAt(box(1300, 1800), start).end, true, "the text got shorter: still at the end");
});

test("the chat's rows are as tall as the screen, so the thread scrolls and the question box stays", () => {
  // Measured in WebKit and Chrome (24 Dec 2026): with an automatic row, a long answer made the chat
  // 2,095 px tall in a 780 px window, and nothing scrolled inside it.
  for (const g of ["GRID_ONE", "GRID_TWO"]) assert.match(s_chat, new RegExp(`const ${g} = "display:grid;grid-template:minmax\\(0,1fr\\) / .*;flex:1 1 0;min-height:0"`));
  // A banner takes its height from the chat, not from the question box (44 px of it was cut off).
  assert.match(readFileSync(new URL("../ui/app/s-chat.css", import.meta.url), "utf8"), /\.main\[data-bottom\]\{display:flex;flex-direction:column\}/);
});
