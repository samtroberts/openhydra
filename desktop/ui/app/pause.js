// Pausing sharing (sharing scheduler, stage 1): the choices the app offers, when each one ends,
// and how a pause is worded. Times are this computer's own clock.

/** The choices in "Pause sharing until…": [key, label]. See [`pauseChoices`] for the labels as of today. */
export const PAUSE_CHOICES = [["30 min", "In 30 minutes"], ["1 h", "In 1 hour"], ["3 h", "In 3 hours"], ["tomorrow", "Tomorrow at 8:00"], ["monday", "Monday at 8:00"], ["manual", "I turn it back on"]];
/** [`PAUSE_CHOICES`] labelled for `now`: on a Monday, "Monday at 8:00" is next week's, and says so. */
export const pauseChoices = (now = new Date()) => PAUSE_CHOICES.map(([k, l]) => [k, k === "monday" && now.getDay() === 1 ? "Next Monday at 8:00" : l]);

const MIN = 60000;
const at8 = (d) => { d.setHours(8, 0, 0, 0); return d.getTime(); };

/** When the pause `choice` ends, as unix ms, counted from `now` (a Date). null: until resumed. */
export function pauseUntil(choice, now = new Date()) {
  const t = now.getTime();
  if (choice === "30 min") return t + 30 * MIN;
  if (choice === "1 h") return t + 60 * MIN;
  if (choice === "3 h") return t + 180 * MIN;
  if (choice === "tomorrow") { const d = new Date(t); d.setDate(d.getDate() + 1); return at8(d); }
  if (choice === "monday") { const d = new Date(t); d.setDate(d.getDate() + (((1 - d.getDay() + 7) % 7) || 7)); return at8(d); }
  return null;
}

const hm = (d) => String(d.getHours()).padStart(2, "0") + ":" + String(d.getMinutes()).padStart(2, "0");
const DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const dayStart = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();

/** When a pause ends, in words: "17:05", "tomorrow at 08:00", "Monday at 08:00", "next Monday at 08:00", "12 Jan at 08:00". */
export function untilWords(ms, now = new Date()) {
  const d = new Date(ms), days = Math.round((dayStart(d) - dayStart(now)) / 86400000);
  if (days <= 0) return hm(d);
  if (days === 1) return "tomorrow at " + hm(d);
  if (days < 7) return DAYS[d.getDay()] + " at " + hm(d);
  // A week today: the same weekday as today, so it is named as next week's.
  if (days === 7) return "next " + DAYS[d.getDay()] + " at " + hm(d);
  return d.getDate() + " " + ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][d.getMonth()] + " at " + hm(d);
}

/** As [`untilWords`], to end a sentence: "at 17:05", "tomorrow at 08:00", "on Monday at 08:00", "next Monday at 08:00". */
export function atWords(ms, now = new Date()) {
  const w = untilWords(ms, now);
  return /^\d\d:\d\d$/.test(w) ? "at " + w : w.startsWith("tomorrow") || w.startsWith("next ") ? w : "on " + w;
}

/** "1 answer", "3 answers". */
export const answers = (n) => `${n} answer${n === 1 ? "" : "s"}`;
