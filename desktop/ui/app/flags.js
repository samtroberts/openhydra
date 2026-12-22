// Build switches. Read here only; everything else asks hidePlanned().
//
// OH_HIDE_PLANNED=1 at build time (desktop/vite.config.ts maps it to __OH_HIDE_PLANNED__ with
// `define`) makes a build that shows none of the parts marked "Planned": they are left out of the
// markup, not dimmed, and nothing links to them (owner, 20 Dec 2026: "Rebuild the test app stripped
// of all the Planned features"). Without it (the default, the unbundled page, the Node tests) the
// Planned parts are drawn and badged as designed.
/* global __OH_HIDE_PLANNED__ */
const BUILT = typeof __OH_HIDE_PLANNED__ !== "undefined" && __OH_HIDE_PLANNED__ === true;
let forTests = null;
/** True in a build made with OH_HIDE_PLANNED=1: nothing marked Planned is drawn, announced or reachable. */
export const hidePlanned = () => (forTests === null ? BUILT : forTests);
/** Tests only: turn the switch on (true) or off (false), or back to the build's own value (null). */
export function setHidePlannedForTests(v) { forTests = v === null || v === undefined ? null : !!v; }
