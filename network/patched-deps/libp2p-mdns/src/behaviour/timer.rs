// Copyright 2018 Parity Technologies (UK) Ltd.
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
// OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.

use std::time::{Duration, Instant};

/// Simple wrapper for the different type of timers
#[derive(Debug)]
#[cfg(any(feature = "async-io", feature = "tokio"))]
pub struct Timer<T> {
    inner: T,
}

/// Builder interface to homogenize the different implementations
#[allow(unreachable_pub)] // Users should not depend on this.
pub trait Builder: Send + Unpin + 'static {
    /// Creates a timer that emits an event once at the given time instant.
    fn at(instant: Instant) -> Self;

    /// Creates a timer that emits events periodically.
    fn interval(duration: Duration) -> Self;

    /// Creates a timer that emits events periodically, starting at start.
    fn interval_at(start: Instant, duration: Duration) -> Self;
}

#[cfg(feature = "async-io")]
pub(crate) mod asio {
    use super::*;
    use async_io::Timer as AsioTimer;
    use futures::Stream;
    use std::{
        pin::Pin,
        task::{Context, Poll},
    };

    /// Async Timer
    pub(crate) type AsyncTimer = Timer<AsioTimer>;
    impl Builder for AsyncTimer {
        fn at(instant: Instant) -> Self {
            Self {
                inner: AsioTimer::at(instant),
            }
        }

        fn interval(duration: Duration) -> Self {
            Self {
                inner: AsioTimer::interval(duration),
            }
        }

        fn interval_at(start: Instant, duration: Duration) -> Self {
            Self {
                inner: AsioTimer::interval_at(start, duration),
            }
        }
    }

    impl Stream for AsyncTimer {
        type Item = Instant;

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Pin::new(&mut self.inner).poll_next(cx)
        }
    }
}

#[cfg(feature = "tokio")]
pub(crate) mod tokio {
    use super::*;
    use ::tokio::time::{self, Instant as TokioInstant, Interval, MissedTickBehavior, Sleep};
    use futures::{Future, Stream};
    use std::{
        pin::Pin,
        task::{Context, Poll},
    };

    /// OpenHydra: a one-shot timer is a sleep, not an interval. Upstream made `at()` an interval
    /// with a period of ~u64::MAX seconds; polled more than 5 ms late (common on Windows, possible
    /// anywhere), tokio's "skip missed ticks" added that period to now and panicked ("overflow when
    /// adding duration to instant"), killing mDNS discovery (Windows run 10 Dec, D1).
    #[derive(Debug)]
    #[doc(hidden)]
    #[allow(unreachable_pub)]
    pub enum TokioInner {
        Interval(Interval),
        /// The sleep, until it has fired once.
        Once(Option<Pin<Box<Sleep>>>),
        /// Tests: a timer whose poll panics.
        #[cfg(test)]
        Panics,
    }

    #[cfg(test)]
    thread_local! {
        /// Tests: panics caught by the guard in `poll_next` on this thread.
        pub(crate) static CAUGHT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// Tokio wrapper
    pub(crate) type TokioTimer = Timer<TokioInner>;
    impl Builder for TokioTimer {
        fn at(instant: Instant) -> Self {
            Self {
                inner: TokioInner::Once(Some(Box::pin(time::sleep_until(TokioInstant::from_std(instant))))),
            }
        }

        fn interval(duration: Duration) -> Self {
            let mut inner = time::interval_at(TokioInstant::now() + duration, duration);
            inner.set_missed_tick_behavior(MissedTickBehavior::Skip);
            Self { inner: TokioInner::Interval(inner) }
        }

        fn interval_at(start: Instant, duration: Duration) -> Self {
            let mut inner = time::interval_at(TokioInstant::from_std(start), duration);
            inner.set_missed_tick_behavior(MissedTickBehavior::Skip);
            Self { inner: TokioInner::Interval(inner) }
        }
    }

    impl Stream for TokioTimer {
        type Item = TokioInstant;

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            // OpenHydra: a panic in a timer is logged and the timer ticks now instead of taking
            // the task that polls it (the swarm's) down with it.
            let polled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match &mut self.inner {
                TokioInner::Interval(i) => i.poll_tick(cx).map(Some),
                TokioInner::Once(slot) => match slot.as_mut() {
                    Some(sleep) => match sleep.as_mut().poll(cx) {
                        Poll::Ready(()) => {
                            *slot = None;
                            Poll::Ready(Some(TokioInstant::now()))
                        }
                        Poll::Pending => Poll::Pending,
                    },
                    // Fired: a one-shot timer never ticks again.
                    None => Poll::Pending,
                },
                #[cfg(test)]
                TokioInner::Panics => panic!("a timer panicked"),
            }));
            match polled {
                Ok(p) => p,
                Err(_) => {
                    #[cfg(test)]
                    CAUGHT.with(|c| c.set(c.get() + 1));
                    tracing::error!("mDNS timer panicked; it ticks now and carries on");
                    self.inner = TokioInner::Once(None);
                    Poll::Ready(Some(TokioInstant::now()))
                }
            }
        }

        fn size_hint(&self) -> (usize, Option<usize>) {
            (usize::MAX, None)
        }
    }
}

#[cfg(all(test, feature = "tokio"))]
mod tests {
    use super::{tokio::TokioTimer, Builder};
    use futures::StreamExt;
    use std::time::{Duration, Instant};

    /// OpenHydra (Windows run 10 Dec, D1): a one-shot timer polled late (its task was busy, or the
    /// machine slept) must tick, not panic with "overflow when adding duration to instant". Upstream
    /// built it as an interval with a period of ~u64::MAX seconds, and tokio's "skip missed ticks"
    /// adds that period to now when a tick is more than 5 ms late.
    #[tokio::test]
    async fn a_one_shot_timer_polled_late_ticks_without_overflow() {
        let mut t = TokioTimer::at(Instant::now());
        std::thread::sleep(Duration::from_millis(30));
        let first = tokio::time::timeout(Duration::from_secs(1), t.next()).await;
        assert!(matches!(first, Ok(Some(_))), "it ticks once");
        assert_eq!(super::tokio::CAUGHT.with(|c| c.get()), 0, "without panicking (the guard caught nothing)");
        // And not again (it is one-shot), however late it is asked.
        std::thread::sleep(Duration::from_millis(30));
        assert!(tokio::time::timeout(Duration::from_millis(100), t.next()).await.is_err(), "no second tick");
    }

    /// A timer that panics is logged and ticks once, and its task carries on.
    #[tokio::test]
    async fn a_timer_that_panics_doesnt_take_its_task_down() {
        let mut t = TokioTimer::at(Instant::now());
        t.inner = super::tokio::TokioInner::Panics;
        assert!(matches!(tokio::time::timeout(Duration::from_secs(1), t.next()).await, Ok(Some(_))));
        assert_eq!(super::tokio::CAUGHT.with(|c| c.get()), 1);
        assert!(tokio::time::timeout(Duration::from_millis(50), t.next()).await.is_err(), "then quiet");
    }

    /// The periodic timers keep their period after a late tick.
    #[tokio::test]
    async fn an_interval_polled_late_keeps_ticking() {
        let mut t = TokioTimer::interval(Duration::from_millis(20));
        std::thread::sleep(Duration::from_millis(60));
        for _ in 0..3 {
            assert!(tokio::time::timeout(Duration::from_secs(1), t.next()).await.is_ok());
        }
    }
}
