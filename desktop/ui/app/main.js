// Entry point of the app's interface: load the shell and every screen (each registers itself on
// UI), wire the one event path, start the live reads, and paint.
import { wireEvents, render, paint } from "./core.js";
import { initShell } from "./shell.js";
import { wireMotion } from "./motion.js";
import { startLive } from "./live.js";
import "./screens.js";

initShell();
wireEvents();
wireMotion();
paint();
startLive().then(render);
