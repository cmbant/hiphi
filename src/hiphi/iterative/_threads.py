"""Thread pools of the Wiener filters, and OpenBLAS restricted to one thread while they (or ducc0) work."""
import contextlib
import ctypes
import os
import threading
from concurrent.futures import ThreadPoolExecutor

_OPENBLAS_HANDLES = None


def _get_openblas_handles():
    global _OPENBLAS_HANDLES
    if _OPENBLAS_HANDLES is not None:
        return _OPENBLAS_HANDLES
    handles = []
    try:
        with open("/proc/self/maps") as f:
            paths = []
            for line in f:
                if "openblas" in line and ".so" in line:
                    p = line.strip().split()[-1]
                    if p not in paths:
                        paths.append(p)
        for p in paths:
            lib = ctypes.CDLL(p)
            for get_n, set_n in (
                ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
                ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
                ("openblas_get_num_threads", "openblas_set_num_threads"),
            ):
                if hasattr(lib, get_n) and hasattr(lib, set_n):
                    handles.append((getattr(lib, get_n), getattr(lib, set_n)))
                    break
    except Exception:           # noqa: BLE001, S110 (then the threads of OpenBLAS are left as they are)
        pass
    _OPENBLAS_HANDLES = handles
    return handles


_RING_POOLS = {}
_BLAS_GUARD_LOCK = threading.Lock()
_BLAS_GUARD_STATE = {"depth": 0}


def _reset_after_fork():
    # worker threads do not survive fork: a child process builds its own pools and starts with a fresh guard
    global _BLAS_GUARD_LOCK
    _RING_POOLS.clear()
    _BLAS_GUARD_LOCK = threading.Lock()
    _BLAS_GUARD_STATE.clear()
    _BLAS_GUARD_STATE["depth"] = 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def _get_ring_pool(nt, use="solver"):
    """A pool of nt threads; tasks must not wait for tasks of the same pool (`use`: the name of the pool)."""
    with _BLAS_GUARD_LOCK:
        pool = _RING_POOLS.get((nt, use))
        if pool is None:
            import atexit
            pool = ThreadPoolExecutor(max_workers=nt)
            _RING_POOLS[nt, use] = pool
            atexit.register(pool.shutdown, False)
        return pool


def _limit_blas():
    """Set OpenBLAS to one thread; returns the function that restores it."""
    # Prefer direct cached OpenBLAS C handles (microsecond overhead vs threadpoolctl scanning loaded libs every call)
    handles = _get_openblas_handles()
    if handles:
        prev = [g() for g, _ in handles]
        for _, s in handles:
            s(1)

        def restore():
            for (_, s), n in zip(handles, prev):
                s(n)
        return restore
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return lambda: None
    return threadpool_limits(limits=1, user_api="blas").restore_original_limits


@contextlib.contextmanager
def _blas_single_thread():
    """Temporarily set OpenBLAS to 1 thread to prevent spin-wait contention during batched small-matrix work
    and outer ThreadPoolExecutor parallelism across m."""
    # the thread count is process-global: only the outermost of overlapping (possibly concurrent) uses saves
    # and restores it, so interleaved exits cannot leave OpenBLAS stuck at one thread
    state = _BLAS_GUARD_STATE
    with _BLAS_GUARD_LOCK:
        if state["depth"] == 0:
            state["restore"] = _limit_blas()
        state["depth"] += 1
    try:
        yield
    finally:
        with _BLAS_GUARD_LOCK:
            state["depth"] -= 1
            if state["depth"] == 0 and "restore" in state:
                state.pop("restore")()


def _map_ranges(work, n, nthreads, parallel=True, least=1):
    """The results of work(start, end) for consecutive ranges of 0..n - 1, a few for each thread."""
    if nthreads > 1 and parallel:
        blk = max(least, n // (4 * nthreads))
        return _get_ring_pool(nthreads).map(lambda s: work(s, min(n, s + blk)), range(0, n, blk))
    return [work(0, n)]
