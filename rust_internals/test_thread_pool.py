"""Tests for the thread_pool port, adapted from the Rust test suite.

Run with: python -m unittest test_thread_pool -v
"""

from __future__ import annotations

import functools
import threading
import time
import unittest

from thread_pool import JobFailed, ThreadPool


class ThreadPoolTests(unittest.TestCase):
    def test_executes_and_returns_result(self) -> None:
        with ThreadPool(2) as pool:
            handle = pool.execute(lambda: 2 + 2)
            self.assertEqual(handle.join(), 4)

    def test_runs_many_jobs_and_join_waits_for_all_of_them(self) -> None:
        with ThreadPool(4) as pool:
            counter = {"n": 0}
            lock = threading.Lock()

            def increment() -> None:
                with lock:
                    counter["n"] += 1

            for _ in range(200):
                pool.execute(increment)

            pool.join()
            self.assertEqual(counter["n"], 200)

    def test_job_failure_is_reported_and_pool_keeps_working(self) -> None:
        with ThreadPool(2) as pool:

            def boom() -> int:
                raise RuntimeError("boom")

            failed = pool.execute(boom)
            with self.assertRaises(JobFailed):
                failed.join()

            # The pool should still be usable after a failing job.
            ok = pool.execute(lambda: 41 + 1)
            self.assertEqual(ok.join(), 42)

    def test_join_blocks_until_slow_jobs_finish(self) -> None:
        with ThreadPool(3) as pool:
            results: list[int] = []
            lock = threading.Lock()

            def slow_append(i: int) -> None:
                time.sleep(0.01)
                with lock:
                    results.append(i)

            for i in range(6):
                pool.execute(functools.partial(slow_append, i))

            pool.join()
            self.assertEqual(len(results), 6)

    def test_shutdown_waits_for_queued_jobs(self) -> None:
        results: list[int] = []
        lock = threading.Lock()

        def append(i: int) -> None:
            with lock:
                results.append(i)

        with ThreadPool(2) as pool:
            for i in range(10):
                pool.execute(functools.partial(append, i))
            # pool.shutdown() runs here via __exit__ and should block
            # until all 10 jobs, not just whichever started first, run.

        self.assertEqual(len(results), 10)

    def test_pool_can_be_shared_across_threads(self) -> None:
        with ThreadPool(4) as pool:

            def run_job(t: int) -> int:
                return pool.execute(lambda: t * 10).join()

            outer_results: list[int] = [0] * 4
            outer_threads = []

            def worker(t: int) -> None:
                outer_results[t] = run_job(t)

            for t in range(4):
                th = threading.Thread(target=worker, args=(t,))
                th.start()
                outer_threads.append(th)
            for th in outer_threads:
                th.join()

            self.assertEqual(sorted(outer_results), [0, 10, 20, 30])

    def test_size_zero_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ThreadPool(0)


if __name__ == "__main__":
    unittest.main()
