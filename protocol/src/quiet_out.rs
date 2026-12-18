// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Printing that never panics. `std`'s `print!`/`println!`/`eprint!`/`eprintln!` panic when the write
//! fails, and a write fails with a broken pipe once nobody reads the output: the desktop app pipes
//! its helpers' output to itself, so when the app is killed every line a helper prints after that
//! panicked whichever thread printed it (live runs 11 Dec: a gateway's signal thread died and it
//! ignored SIGTERM; a provider's serve loop died with exit 101 on "network change … re-announcing",
//! before it could tell the network it was leaving).
//!
//! Each crate root of the protocol, network and agent crates (`lib.rs`, the agent's `main.rs`, the
//! network's `bootstrap_bin.rs`)
//! declares, before its first module, `print!`, `println!`, `eprint!` and `eprintln!` macros that
//! call these functions instead. A `macro_rules!` macro shadows the standard one in every module
//! declared after it, so every call site in the crate uses them and a new one can't forget to
//! (`agent/src/quiet_out_guard.rs` checks the declarations stay where they must, and that nothing
//! calls `std`'s by path). What is written
//! when the output works is exactly what `std` wrote. In test builds (`cfg(test)`) the crates keep
//! `std`'s macros, so the test harness still captures what tests print.

use std::fmt::Arguments;
use std::io::{ErrorKind, Write};
use std::sync::atomic::{AtomicBool, Ordering};

/// Set once a write to standard output failed with a broken pipe: nobody will ever read it again
/// (the reader is gone), so later lines skip the write instead of failing one by one (12 Dec 2026:
/// an orphaned helper made one failed write per log line until it exited).
static OUT_GONE: AtomicBool = AtomicBool::new(false);
/// The same for standard error.
static ERR_GONE: AtomicBool = AtomicBool::new(false);

/// Write `args` (and a newline if `line`) to one stream unless it is known to be gone; a broken pipe
/// marks it gone, any other failure is ignored and the next line tries again.
fn write_to(mut w: impl Write, gone: &AtomicBool, args: Arguments<'_>, line: bool) {
    if gone.load(Ordering::Relaxed) {
        return;
    }
    let mut r = w.write_fmt(args);
    if line && r.is_ok() {
        r = w.write_all(b"\n");
    }
    if let Err(e) = r {
        if e.kind() == ErrorKind::BrokenPipe {
            gone.store(true, Ordering::Relaxed);
        }
    }
}

/// `print!`: to standard output; a failed write is ignored.
pub fn out(args: Arguments<'_>) {
    write_to(std::io::stdout().lock(), &OUT_GONE, args, false);
}

/// `println!`: one line to standard output, written under one lock; a failed write is ignored.
pub fn out_line(args: Arguments<'_>) {
    write_to(std::io::stdout().lock(), &OUT_GONE, args, true);
}

/// `eprint!`: to standard error; a failed write is ignored.
pub fn err(args: Arguments<'_>) {
    write_to(std::io::stderr().lock(), &ERR_GONE, args, false);
}

/// `eprintln!`: one line to standard error, written under one lock; a failed write is ignored.
pub fn err_line(args: Arguments<'_>) {
    write_to(std::io::stderr().lock(), &ERR_GONE, args, true);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    /// A sink that fails every write with `kind`, counting the attempts.
    struct Failing<'a> {
        kind: ErrorKind,
        calls: &'a std::cell::Cell<u32>,
    }
    impl Write for Failing<'_> {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            self.calls.set(self.calls.get() + 1);
            Err(io::Error::from(self.kind))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_broken_pipe_stops_later_writes_to_that_stream() {
        let gone = AtomicBool::new(false);
        let calls = std::cell::Cell::new(0);
        write_to(Failing { kind: ErrorKind::BrokenPipe, calls: &calls }, &gone, format_args!("one"), true);
        assert!(gone.load(Ordering::Relaxed), "a broken pipe marks the stream gone");
        let after_first = calls.get();
        assert_eq!(after_first, 1, "the newline isn't tried after the line itself failed");
        for _ in 0..5 {
            write_to(Failing { kind: ErrorKind::BrokenPipe, calls: &calls }, &gone, format_args!("more"), true);
        }
        assert_eq!(calls.get(), after_first, "nothing more is written once the reader is gone");
    }

    #[test]
    fn other_failures_dont_silence_the_stream() {
        let gone = AtomicBool::new(false);
        let calls = std::cell::Cell::new(0);
        // (Not `Interrupted`: `std`'s `write_fmt`/`write_all` retry that one themselves.)
        write_to(Failing { kind: ErrorKind::Other, calls: &calls }, &gone, format_args!("x"), false);
        write_to(Failing { kind: ErrorKind::WouldBlock, calls: &calls }, &gone, format_args!("y"), false);
        assert!(!gone.load(Ordering::Relaxed), "only a broken pipe means nobody will read again");
        assert_eq!(calls.get(), 2, "each line is tried");
    }

    #[test]
    fn a_working_stream_gets_exactly_what_std_wrote() {
        let gone = AtomicBool::new(false);
        let mut buf = Vec::new();
        write_to(&mut buf, &gone, format_args!("a {}", 1), true);
        write_to(&mut buf, &gone, format_args!("b"), false);
        assert_eq!(buf, b"a 1\nb");
        assert!(!gone.load(Ordering::Relaxed));
    }
}
