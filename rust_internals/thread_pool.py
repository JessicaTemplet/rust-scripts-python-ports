"""A fixed-size thread pool, ported from a from-scratch Rust implementation.

Unlike memory_arena in this same folder, this one translates faithfully:
the coordination primitives the Rust version hand-rolled (a mutex-guarded
job queue, a condvar-backed job counter for join(), a per-job channel for
results) all have direct standard-library equivalents in Python --
queue.Queue, threading.Condition, and concurrent.futures.Future. The
architecture below mirrors the original one-to-one.

The one real caveat, and it matters: CPython's GIL means these worker
threads can't run pure-Python CPU-bound code in parallel the way the
Rust version's OS threads can. This pool still gets you real concurrency
for I/O-bound jobs (network calls, file I/O, subprocess calls, anything
that releases the GIL while it waits), and for CPU-bound work that calls
out to C extensions which release the GIL (e.g. much of numpy). For
CPU-bound pure-Python work, use multiprocessing.Pool or
concurrent.futures.ProcessPoolExecutor instead -- this module exists to
port the Rust *architecture*, not to claim it sidesteps the GIL.
"""

from __future__ import annotations

import queue
import threading
import traceback
from concurrent.futures import CancelledError, Future
from typing import Callable, TypeVar

T = TypeVar("T")

_SHUTDOWN = object()  # sentinel pushed onto the queue to stop a worker


class JobFailed(Exception):
    """Raised by JobHandle.join() when the job raised instead of returning
    a value. Wraps the original exception, mirroring the Rust version's
    `Result<T, JobPanicked>` with an exception instead of a Result type,
    which is the idiomatic Python equivalent.
    """

    def __init__(self, original: BaseException) -> None:
        self.original = original
        super().__init__(f"the worker running this job failed: {original!r}")


class JobHandle:
    """A handle to a job's eventual result, returned by ThreadPool.execute."""

    __slots__ = ("_future",)

    def __init__(self, future: "Future") -> None:
        self._future = future

    def join(self) -> object:
        """Blocks until the job finishes, returning its result, or raising
        JobFailed if the job raised instead of completing normally.
        """
        try:
            return self._future.result()
        except CancelledError:
            raise JobFailed(RuntimeError("job was cancelled before it ran")) from None
        except BaseException as exc:  # noqa: BLE001 - mirrors catch_unwind's blanket catch
            raise JobFailed(exc) from exc


class ThreadPool:
    """A fixed-size pool of worker threads that run submitted jobs.

    Use it as a context manager so `join()`-then-`shutdown()` happens
    automatically on exit, mirroring the Rust version's Drop impl (send
    one shutdown token per worker after all queued jobs, then join every
    worker thread). Python has no scope-based destructor to rely on for
    this implicitly, so the context manager is the idiomatic substitute;
    `shutdown()` is also available to call directly.
    """

    def __init__(self, size: int) -> None:
        if size <= 0:
            raise ValueError("thread pool size must be at least 1")

        self._queue: queue.Queue = queue.Queue()
        self._active_jobs = 0
        self._lock = threading.Lock()
        self._all_done = threading.Condition(self._lock)
        self._shutdown_called = False

        self._workers = [
            threading.Thread(target=self._worker_loop, name=f"worker-{i}", args=(i,))
            for i in range(size)
        ]
        for worker in self._workers:
            worker.start()

    def _worker_loop(self, worker_id: int) -> None:
        while True:
            item = self._queue.get()
            if item is _SHUTDOWN:
                break

            func, future = item
            if future.set_running_or_notify_cancel():
                try:
                    result = func()
                except BaseException as exc:  # noqa: BLE001 - a job that raises shouldn't kill the worker
                    print(f"worker {worker_id}: job raised: {exc}", flush=True)
                    traceback.print_exc()
                    future.set_exception(exc)
                else:
                    future.set_result(result)

            with self._all_done:
                self._active_jobs -= 1
                if self._active_jobs == 0:
                    self._all_done.notify_all()

    def execute(self, func: Callable[[], T]) -> JobHandle:
        """Submits a zero-argument callable to the pool and returns a
        handle that can be used to wait for and collect its result.

        Use functools.partial (or a lambda) to pass arguments, e.g.
        `pool.execute(functools.partial(compute, x, y))`.
        """
        future: Future = Future()

        with self._all_done:
            self._active_jobs += 1

        self._queue.put((func, future))
        return JobHandle(future)

    def join(self) -> None:
        """Blocks the calling thread until every job submitted so far has
        finished running (whether it returned normally or raised). Jobs
        submitted concurrently from another thread while join() is
        waiting may or may not be waited for too -- same caveat as the
        Rust version.
        """
        with self._all_done:
            while self._active_jobs != 0:
                self._all_done.wait()

    @property
    def worker_count(self) -> int:
        return len(self._workers)

    def shutdown(self) -> None:
        """Waits for queued jobs to finish, then stops all worker threads.
        Safe to call more than once.
        """
        if self._shutdown_called:
            return
        self._shutdown_called = True

        # One shutdown token per worker. Since the job queue is FIFO,
        # these land after every job already submitted via execute(), so
        # workers drain all real work first -- shutting down does not
        # abandon queued jobs.
        for _ in self._workers:
            self._queue.put(_SHUTDOWN)

        for worker in self._workers:
            worker.join()

    def __enter__(self) -> "ThreadPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.shutdown()
