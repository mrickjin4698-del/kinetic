//! Passes that several sequences share.
//!
//! Every sequence that runs at once calls [`Convoy::run`] from its own
//! thread with the work of its next pass. The calls gather until every
//! sequence registered for a [`Seat`] has a pass waiting, or until the
//! first has waited [`GATHER`]. A caller in the next pass runs its jobs
//! while the others wait for their results. A sequence joins
//! when it asks for a seat and leaves by dropping it.
//!
//! A convoy can also hold a device that only one thread may drive at a
//! time. A seat then holds the device too, except while its sequence waits
//! for a pass or steps [`Seat::away`], so seated threads take turns on it
//! and the one that starts a pass drives it for everyone.

use std::ops::Range;
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

/// Longest a pass waits for seated sequences that are busy elsewhere, such
/// as one writing to a slow client.
const GATHER: Duration = Duration::from_millis(5);

/// Gathers the work of concurrent callers into shared passes.
pub(crate) struct Convoy<J, R> {
    queue: Mutex<Queue<J, R>>,
    turn: Condvar,
    /// A device's maximum shared batch width. CPU passes can take all jobs.
    device_batch: Option<usize>,
}

struct Queued<J> {
    id: u64,
    job: J,
    rows: usize,
    shareable: bool,
}

struct Queue<J, R> {
    seats: usize,
    next: u64,
    waiting: Vec<Queued<J>>,
    /// Starts the gather window for the next pass.
    since: Option<Instant>,
    /// The oldest job gave way to shorter work and gets the next pass.
    front_next: bool,
    /// Results not yet collected; `None` for jobs of a pass that panicked.
    done: Vec<(u64, Option<R>)>,
    running: bool,
    /// The thread driving the device.
    holder: Option<ThreadId>,
}

/// A sequence's place in the passes of a model: they wait for its work
/// while it is held.
pub struct Seat<'c> {
    convoy: &'c dyn Turns,
}

trait Turns {
    fn leave(&self);
    fn release(&self);
    fn take(&self);
}

impl Seat<'_> {
    /// Runs `f` without holding the device, as for work that may block,
    /// such as handing tokens to a client.
    pub fn away<T>(&self, f: impl FnOnce() -> T) -> T {
        struct Reacquire<'a>(&'a dyn Turns);

        impl Drop for Reacquire<'_> {
            fn drop(&mut self) {
                self.0.take();
            }
        }

        self.convoy.release();
        // The caller may drop device state if host work panics.
        let _reacquire = Reacquire(self.convoy);
        f()
    }
}

impl Drop for Seat<'_> {
    fn drop(&mut self) {
        self.convoy.leave();
    }
}

impl<J, R> Default for Convoy<J, R> {
    fn default() -> Self {
        Convoy {
            queue: Mutex::new(Queue {
                seats: 0,
                next: 0,
                waiting: Vec::new(),
                since: None,
                front_next: false,
                done: Vec::new(),
                running: false,
                holder: None,
            }),
            turn: Condvar::new(),
            device_batch: None,
        }
    }
}

impl<J, R> Turns for Convoy<J, R> {
    fn leave(&self) {
        let mut q = self.lock();
        q.seats -= 1;
        Self::let_go(&mut q);
        drop(q);
        self.turn.notify_all();
    }

    fn release(&self) {
        Self::let_go(&mut self.lock());
        self.turn.notify_all();
    }

    fn take(&self) {
        let q = self.lock();
        drop(self.hold(q));
    }
}

impl<J, R> Convoy<J, R> {
    fn lock(&self) -> MutexGuard<'_, Queue<J, R>> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A convoy whose seats and passes hold a device.
    #[cfg(any(test, feature = "cuda"))]
    pub fn for_device(batch: usize) -> Self {
        Convoy {
            device_batch: Some(batch),
            ..Convoy::default()
        }
    }

    /// Registers one more sequence and waits for the device, if there is one.
    /// Registering first lets a pass make room for a caller awaiting its seat.
    pub fn seat(&self) -> Seat<'_> {
        let mut q = self.lock();
        q.seats += 1;
        drop(self.hold(q));
        Seat { convoy: self }
    }

    /// Sequences registered for passes, including those waiting for the device.
    #[cfg(feature = "cuda")]
    pub fn seats(&self) -> usize {
        self.lock().seats
    }

    /// Waits until this thread may drive the device and takes it.
    fn hold<'q>(&self, mut q: MutexGuard<'q, Queue<J, R>>) -> MutexGuard<'q, Queue<J, R>> {
        if self.device_batch.is_none() {
            return q;
        }
        let me = thread::current().id();
        while q.holder.is_some_and(|h| h != me) {
            q = self.turn.wait(q).unwrap_or_else(PoisonError::into_inner);
        }
        q.holder = Some(me);
        q
    }

    fn let_go(q: &mut Queue<J, R>) -> bool {
        let held = q.holder == Some(thread::current().id());
        if held {
            q.holder = None;
        }
        held
    }

    /// A device pass runs one independent job or a batch of compatible rows.
    /// An independent job at the front can give way to a job with fewer rows
    /// once.
    fn next_pass(&self, q: &Queue<J, R>) -> Range<usize> {
        let Some(batch) = self.device_batch else {
            return 0..q.waiting.len();
        };
        let head = &q.waiting[0];
        let start = if q.front_next || head.shareable {
            0
        } else {
            q.waiting
                .iter()
                .enumerate()
                .min_by_key(|(_, job)| job.rows)
                .map_or(0, |(i, _)| i)
        };
        let first = &q.waiting[start];
        let mut end = start + 1;
        if first.shareable {
            let mut rows = first.rows;
            for next in &q.waiting[end..] {
                if !next.shareable || rows + next.rows > batch {
                    break;
                }
                rows += next.rows;
                end += 1;
            }
        }
        start..end
    }

    /// Runs `job` in the next pass and returns its result. The caller that
    /// starts a pass runs `pass` on the jobs of everyone in it, in the order
    /// they arrived, and must give one result per job back.
    pub fn run(&self, job: J, pass: impl FnOnce(Vec<J>) -> Vec<R>) -> R {
        self.run_rows(job, 1, true, pass)
    }

    /// Runs a job of `rows` inputs, which can share a device pass when
    /// `shareable` is true.
    pub fn run_rows(
        &self,
        job: J,
        rows: usize,
        shareable: bool,
        pass: impl FnOnce(Vec<J>) -> Vec<R>,
    ) -> R {
        let me = thread::current().id();
        let mut q = self.lock();
        // seated callers hold the device and get it back with their result
        let seated = q.holder == Some(me);
        let id = q.next;
        q.next += 1;
        q.waiting.push(Queued {
            id,
            job,
            rows,
            shareable,
        });
        q.since.get_or_insert_with(Instant::now);
        if self.device_batch.is_some() && !seated {
            self.turn.notify_all();
        }
        let selected = loop {
            if let Some(i) = q.done.iter().position(|d| d.0 == id) {
                let (_, result) = q.done.swap_remove(i);
                if seated {
                    q = self.hold(q);
                }
                drop(q);
                return result.expect("a shared pass failed");
            }
            let waited = q.since.map_or(Duration::ZERO, |t| t.elapsed());
            let free = q.holder.is_none_or(|h| h == me);
            if !q.running
                && free
                && !q.waiting.is_empty()
                && (q.waiting.len() >= q.seats || waited >= GATHER)
            {
                let range = self.next_pass(&q);
                if q.waiting[range.clone()].iter().any(|job| job.id == id) {
                    break range;
                }
            }
            if Self::let_go(&mut q) {
                self.turn.notify_all();
            }
            // past GATHER only a pass ending or the device coming free lets us on
            let left = GATHER.saturating_sub(waited);
            q = if q.running || left.is_zero() {
                self.turn.wait(q).unwrap_or_else(PoisonError::into_inner)
            } else {
                let (q, _) = self
                    .turn
                    .wait_timeout(q, left)
                    .unwrap_or_else(PoisonError::into_inner);
                q
            };
        };

        q.running = true;
        q.since = None;
        q.front_next = selected.start > 0;
        if self.device_batch.is_some() {
            q.holder = Some(me);
        }
        let (ids, jobs): (Vec<u64>, Vec<J>) = q
            .waiting
            .drain(selected)
            .map(|entry| (entry.id, entry.job))
            .unzip();
        drop(q);
        let results = panic::catch_unwind(AssertUnwindSafe(|| pass(jobs)));
        let mut q = self.lock();
        q.running = false;
        if !seated {
            Self::let_go(&mut q);
        }
        if !q.waiting.is_empty() {
            q.since = Some(Instant::now());
        }
        let mut mine = None;
        let outcome = match results {
            Ok(results) => {
                assert_eq!(results.len(), ids.len(), "one result per job");
                for (i, r) in ids.into_iter().zip(results) {
                    match i == id {
                        true => mine = Some(r),
                        false => q.done.push((i, Some(r))),
                    }
                }
                Ok(())
            }
            Err(payload) => {
                q.done.extend(ids.into_iter().map(|i| (i, None)));
                Err(payload)
            }
        };
        drop(q);
        self.turn.notify_all();
        if let Err(payload) = outcome {
            panic::resume_unwind(payload);
        }
        mine.expect("the caller's job ran")
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;
    use std::time::{Duration, Instant};

    use super::{Convoy, Queued};

    #[test]
    fn seated_callers_share_passes_and_get_their_own_results() {
        let convoy = Convoy::<usize, usize>::default();
        let passes = AtomicUsize::new(0);
        let widest = AtomicUsize::new(0);
        let seated = Barrier::new(4);
        std::thread::scope(|s| {
            for caller in 0..4 {
                let (convoy, passes, widest, seated) = (&convoy, &passes, &widest, &seated);
                s.spawn(move || {
                    let _seat = convoy.seat();
                    seated.wait();
                    for step in 0..50 {
                        let job = caller * 1000 + step;
                        let got = convoy.run(job, |jobs| {
                            passes.fetch_add(1, Ordering::Relaxed);
                            widest.fetch_max(jobs.len(), Ordering::Relaxed);
                            jobs.iter().map(|j| j * 2).collect()
                        });
                        assert_eq!(got, job * 2);
                    }
                });
            }
        });
        assert_eq!(widest.load(Ordering::Relaxed), 4);
        assert!(passes.load(Ordering::Relaxed) < 200);
    }

    #[test]
    fn a_waiting_sequence_counts_before_the_device_is_free() {
        let convoy = Convoy::<usize, usize>::for_device(16);
        std::thread::scope(|scope| {
            let first = convoy.seat();
            let waiting = scope.spawn(|| {
                let _seat = convoy.seat();
                convoy.run(17, |jobs| jobs)
            });
            let deadline = Instant::now() + Duration::from_secs(2);
            while convoy.lock().seats != 2 {
                assert!(
                    Instant::now() < deadline,
                    "a waiting seat was not registered"
                );
                std::thread::yield_now();
            }
            drop(first);
            assert_eq!(waiting.join().unwrap(), 17);
        });
    }

    #[test]
    fn an_independent_pass_yields_once_to_shorter_batched_work() {
        let convoy = Convoy::<(), ()>::for_device(16);
        let mut q = convoy.lock();
        for (id, (rows, shareable)) in [(512, false), (128, false), (4, true), (8, true), (8, true)]
            .into_iter()
            .enumerate()
        {
            q.waiting.push(Queued {
                id: id as u64,
                job: (),
                rows,
                shareable,
            });
        }
        let shorter = convoy.next_pass(&q);
        assert_eq!(shorter, 2..4);
        drop(q.waiting.drain(shorter));
        q.front_next = true;
        assert_eq!(convoy.next_pass(&q), 0..1);
    }

    #[test]
    fn seats_on_a_device_take_turns_and_still_share_passes() {
        let convoy = Convoy::<usize, usize>::for_device(16);
        let inside = AtomicUsize::new(0);
        let widest = AtomicUsize::new(0);
        let alone = |inside: &AtomicUsize| {
            assert_eq!(
                inside.fetch_add(1, Ordering::SeqCst),
                0,
                "two threads on the device"
            );
            std::thread::yield_now();
            inside.fetch_sub(1, Ordering::SeqCst);
        };
        // sharing passes depends on scheduling, so a busy runner gets a few
        // rounds before the test calls it a failure
        for _ in 0..50 {
            if widest.load(Ordering::Relaxed) > 1 {
                break;
            }
            std::thread::scope(|s| {
                for caller in 0..4 {
                    let (convoy, inside, widest) = (&convoy, &inside, &widest);
                    s.spawn(move || {
                        let seat = convoy.seat();
                        for step in 0..30 {
                            alone(inside);
                            let job = caller * 1000 + step;
                            let got = convoy.run(job, |jobs| {
                                alone(inside);
                                widest.fetch_max(jobs.len(), Ordering::Relaxed);
                                jobs.iter().map(|j| j + 1).collect()
                            });
                            assert_eq!(got, job + 1);
                            seat.away(std::thread::yield_now);
                        }
                    });
                }
            });
        }
        assert!(widest.load(Ordering::Relaxed) > 1);
    }

    #[test]
    fn a_seat_reacquires_the_device_when_host_work_panics() {
        let convoy = Convoy::<(), ()>::for_device(16);
        let seat = convoy.seat();
        let result = catch_unwind(AssertUnwindSafe(|| {
            seat.away(|| panic!("host work failed"));
        }));
        assert!(result.is_err());
        assert_eq!(convoy.lock().holder, Some(std::thread::current().id()));
    }

    #[test]
    fn a_failed_pass_fails_every_job_in_it() {
        let convoy = Convoy::<usize, usize>::default();
        let r = catch_unwind(|| convoy.run(1, |_| panic!("device lost")));
        assert!(r.is_err());
        assert_eq!(convoy.run(2, |jobs| jobs), 2);
    }
}
