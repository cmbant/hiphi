"""Run-time settings: the number of threads used by ducc0 and by the OpenMP kernels."""
import os

NTHREADS = int(os.environ.get("OMP_NUM_THREADS", 0)) or os.cpu_count() or 1


def set_nthreads(n):
    """Threads for ducc0 transforms (the OpenMP kernels follow OMP_NUM_THREADS, read when they are first loaded)."""
    global NTHREADS
    NTHREADS = max(1, int(n))


def nthreads():
    return NTHREADS


def cache_dir():
    """Directory for run-time build products: $QEBIAS_CACHE, else ~/.cache/qebias."""
    d = os.environ.get("QEBIAS_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "qebias")
    os.makedirs(d, exist_ok=True)
    return d
