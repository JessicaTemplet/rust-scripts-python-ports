"""Demonstrates the thread pool: typed results, failure recovery,
fire-and-forget jobs, and clean shutdown via the context manager.
"""

from __future__ import annotations

import functools

from thread_pool import JobFailed, ThreadPool


def square(n: int) -> int:
    return n * n


def boom() -> None:
    raise RuntimeError("deliberate failure for the demo")


def fire_and_forget(i: int) -> None:
    print(f"fire-and-forget job {i} running")


def main() -> None:
    with ThreadPool(4) as pool:
        print(f"started a pool with {pool.worker_count} workers")

        handles = [pool.execute(functools.partial(square, n)) for n in range(1, 9)]
        squares = [h.join() for h in handles]
        print(f"squares: {squares}")

        failing = pool.execute(boom)
        try:
            failing.join()
        except JobFailed as e:
            print(f"as expected, that job failed: {e}")

        recovered = pool.execute(lambda: 2 + 2).join()
        print(f"pool still works after a failure: 2 + 2 = {recovered}")

        for i in range(5):
            pool.execute(functools.partial(fire_and_forget, i))
        pool.join()
        print("all fire-and-forget jobs finished")


if __name__ == "__main__":
    main()
