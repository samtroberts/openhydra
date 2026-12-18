// The sharing schedule (sharing scheduler, stages 2 and 3): the week's letters, the starting
// points, and the schedule's own clock. Pure helpers, shared by the Scheduler tab and its tests.
//
// A week is { mon, tue, wed, thu, fri, sat, sun }, each 24 letters, one an hour from midnight:
// F share, O off, L light sharing (fewer requests at a time), P private only.

export const DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];
export const DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
/** The paint modes: letter → [name, what it does]. */
export const MODES = {
  F: ["Full", "Share as set on the Models tab"],
  L: ["Light sharing", "Fewer requests at a time"],
  P: ["Only my devices and groups", "Nothing is listed for the public; your own devices and private groups are still served"],
  O: ["Off", "Finish what is running, then share nothing"],
};

const every = (day) => Object.fromEntries(DAYS.map((d) => [d, day]));
const weekdays = (work, rest) => Object.fromEntries(DAYS.map((d, i) => [d, i < 5 ? work : rest]));
const F24 = "F".repeat(24), O24 = "O".repeat(24);
/** The starting points: key → [label, week]. "custom" is whatever matches none of them. */
export const PRESETS = {
  always: ["Always on", every(F24)],
  // Off while you work at this computer on weekdays (08:00–18:00); on at night and at weekends.
  nights: ["Nights and weekends", weekdays("FFFFFFFFOOOOOOOOOOFFFFFF", F24)],
  // On only while you are out at work on weekdays (09:00–18:00).
  away: ["When I'm away", weekdays("OOOOOOOOOFFFFFFFFFOOOOOO", O24)],
};
/** Which starting point `week` is: "always" | "nights" | "away" | "custom". */
export function presetOf(week) {
  for (const [k, [, w]] of Object.entries(PRESETS)) if (DAYS.every((d) => w[d] === week?.[d])) return k;
  return "custom";
}
/** `week` with hour `h` of day index `d` painted `letter` (a new object; the same one when nothing changes). */
export function paint(week, d, h, letter) {
  const day = week[DAYS[d]];
  if (!day || h < 0 || h > 23 || !MODES[letter] || day[h] === letter) return week;
  return { ...week, [DAYS[d]]: day.slice(0, h) + letter + day.slice(h + 1) };
}

/** `week` with every hour in the rectangle between (d0, h0) and (d1, h1) painted `letter`. */
export function paintRect(week, d0, h0, d1, h1, letter) {
  let out = week;
  for (let d = Math.min(d0, d1); d <= Math.max(d0, d1); d++) for (let h = Math.min(h0, h1); h <= Math.max(h0, h1); h++) out = paint(out, d, h, letter);
  return out;
}

/** The day (0 = Monday), hour and "Thu 21:25" of `at` (a Date) on the clock of time zone `tz`. null if the zone isn't known here. */
export function clockIn(tz, at = new Date()) {
  try {
    const parts = Object.fromEntries(new Intl.DateTimeFormat("en-GB", { timeZone: tz, weekday: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23" }).formatToParts(at).map((p) => [p.type, p.value]));
    const day = DAY_NAMES.indexOf(parts.weekday), hour = Number(parts.hour) % 24;
    if (day < 0 || Number.isNaN(hour)) return null;
    return { day, hour, words: `${parts.weekday} ${String(hour).padStart(2, "0")}:${parts.minute}` };
  } catch { return null; }
}
/** A unix-ms time on the clock of `tz`, for a status line: "Thu 07:55". */
export const whenIn = (tz, ms) => clockIn(tz, new Date(ms))?.words || "";

/** How many hours of the week each letter has: { F, L, P, O }. */
export function hoursByMode(week) {
  const n = { F: 0, L: 0, P: 0, O: 0 };
  for (const d of DAYS) for (const c of week?.[d] || "") if (c in n) n[c]++;
  return n;
}
