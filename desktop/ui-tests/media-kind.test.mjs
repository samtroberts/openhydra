// The kind of media a model makes, read from its name (18 Dec 2026): the Create tab's `kindOf`
// (ui/app/s-create.js) and the gateway's image and speech routes (agent/src/media.rs
// `kind_of_model`) must agree, so both are checked against one table,
// agent/src/media_kind_cases.json. The page isn't changed: its function is read from its source.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { modelCat } = await import("../ui/format.js");
const { displayModelName } = await import("../ui/models.js");

function pageKindOf() {
  const src = readFileSync(new URL("../ui/app/s-create.js", import.meta.url), "utf8");
  const start = src.indexOf("const VIDEO_RX"), end = src.indexOf("const mediaModels");
  assert.ok(start > 0 && end > start, "kindOf is where it was");
  return new Function("displayModelName", "modelCat", src.slice(start, end) + "; return kindOf;")(displayModelName, modelCat);
}

test("the Create tab and the gateway read a model's kind from its name the same way", () => {
  const kindOf = pageKindOf();
  const cases = JSON.parse(readFileSync(new URL("../../agent/src/media_kind_cases.json", import.meta.url), "utf8"));
  assert.ok(cases.length >= 30);
  for (const [name, kind] of cases) assert.equal(kindOf(name), kind, name);
});
