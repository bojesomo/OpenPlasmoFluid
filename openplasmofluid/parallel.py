"""Thread limits for worker processes.

Each process of a Pool otherwise starts one OpenBLAS / OpenMP / PyTorch thread per CPU
core. With W workers on C cores that is W x C threads competing for C cores, and the small
linear-algebra calls of the simulator (4x4 solves in adding-doubling) slow down by an
order of magnitude (measured: 8.6x with only two threads per worker on two cores).
Every pool in the package calls limit_threads(1) in its initializer, and spawned children
inherit single_thread_env().
"""
from __future__ import annotations

import contextlib
import os

_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
         "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")


def limit_threads(n: int = 1):
    """Limit BLAS/OpenMP (via threadpoolctl) and PyTorch threads in this process."""
    for v in _VARS:
        os.environ[v] = str(n)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n)
    except ImportError:
        pass
    import sys
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        torch.set_num_threads(n)


@contextlib.contextmanager
def single_thread_env():
    """Environment for spawned children: they start with one thread per library."""
    old = {v: os.environ.get(v) for v in _VARS}
    for v in _VARS:
        os.environ[v] = "1"
    try:
        yield
    finally:
        for v, x in old.items():
            if x is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = x


def default_workers():
    """Physical-ish core count to use by default."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


class _SafePool:
    def __init__(self, ex):
        self._ex = ex

    def map(self, fn, iterable, chunksize=1):
        from concurrent.futures.process import BrokenProcessPool
        try:
            return list(self._ex.map(fn, iterable, chunksize=max(1, int(chunksize))))
        except BrokenProcessPool as e:
            raise RuntimeError("a worker process died while computing (most often killed by the operating "
                               "system for lack of memory; check `dmesg | grep -i kill`); reduce `workers` "
                               "or stop other jobs and re-run") from e


@contextlib.contextmanager
def safe_pool(start, processes, initializer=None, initargs=()):
    """Process pool whose map() fails loudly instead of hanging when a worker dies.

    multiprocessing.Pool replaces a worker that is killed (e.g. by the out-of-memory killer) and then
    waits forever for the lost task, so a whole experiment can stall without any error. A
    concurrent.futures pool marks itself broken and raises instead. start: "spawn", "fork",
    "forkserver" or None for the platform default."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ctx = mp.get_context(start) if start else None
    ex = ProcessPoolExecutor(max_workers=int(processes), mp_context=ctx, initializer=initializer,
                             initargs=tuple(initargs))
    try:
        yield _SafePool(ex)
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
