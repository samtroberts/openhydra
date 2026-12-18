// A minimal browser for loading the app's interface in Node: enough of window, document,
// localStorage and friends for the modules to import and for screens to be drawn to strings.
// No layout, no real DOM: setHTML just stores the markup on the stub element.
import { register } from "node:module";

// The older modules import each other without ".js" (the bundler resolves that); Node needs it.
register("data:text/javascript," + encodeURIComponent(`
export async function resolve(spec, ctx, next) {
  if (/^\\.\\.?\\//.test(spec) && !/\\.[a-z]+$/i.test(spec)) { try { return await next(spec + ".js", ctx); } catch {} }
  return next(spec, ctx);
}`), import.meta.url);

const els = new Map();
function el(id = "") {
  const e = {
    id, innerHTML: "", className: "", textContent: "", value: "", style: {}, dataset: {}, children: [], scrollTop: 0, scrollHeight: 0, offsetWidth: 0,
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setAttribute() {}, removeAttribute() {}, getAttribute: () => null, hasAttribute: () => false, toggleAttribute() {},
    addEventListener() {}, removeEventListener() {}, appendChild(c) { return c; }, insertBefore(c) { return c; }, remove() {},
    querySelector: () => null, querySelectorAll: () => [], closest: () => null, contains: () => false, matches: () => false,
    focus() {}, blur() {}, click() {}, getBoundingClientRect: () => ({ left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 }),
    insertAdjacentHTML() {}, animate: () => ({}), scrollIntoView() {},
  };
  return e;
}
// The preview's stand-in backend starts with example private groups and some coding tools connected;
// the tests start with neither (a test that needs groups sets them, or sets `__ohMock.demoGroups = true`
// and reads them again; tools: `__ohMock.connected`, `toolOver`, or `demoTools = true`).
const store = new Map([["oh_mock", JSON.stringify({ demoGroups: false, demoTools: false })]]);
globalThis.localStorage = { getItem: (k) => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)), removeItem: (k) => store.delete(k) };
globalThis.document = {
  documentElement: Object.assign(el("html"), { dataset: { motion: "off" } }), body: el("body"), activeElement: null,
  getElementById: (id) => { if (!els.has(id)) els.set(id, el(id)); return els.get(id); },
  querySelector: () => null, querySelectorAll: () => [], createElement: () => el(), addEventListener() {}, removeEventListener() {},
};
globalThis.window = globalThis;
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
globalThis.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
Object.defineProperty(globalThis, "navigator", { value: { platform: "MacIntel", userAgent: "node", clipboard: { writeText: async () => {} } }, configurable: true });
globalThis.requestAnimationFrame = (f) => setTimeout(f, 0);
globalThis.innerWidth = 1100; globalThis.innerHeight = 720;
globalThis.location = { hash: "", href: "http://localhost/" };
globalThis.HTMLElement = function HTMLElement() {};
export const stubElement = (id) => document.getElementById(id);
