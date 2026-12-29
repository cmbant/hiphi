"""Run-time settings: the number of threads used by ducc0 and by the OpenMP kernels."""
import os


def _default_nthreads():
    """The first (outermost) value of OMP_NUM_THREADS if that is a positive integer, or else the CPUs available."""
    try:
        n = int(os.environ.get("OMP_NUM_THREADS", "").split(",")[0])
    except ValueError:
        n = 0
    if n > 0:
        return n
    return (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()) or 1


NTHREADS = _default_nthreads()
if not os.environ.get("OMP_NUM_THREADS", "1").strip().isdecimal():
    # ducc0 (imported after this) fails with other values, such as the list 4,2 of nested levels
    os.environ.setdefault("DUCC0_NUM_THREADS", str(NTHREADS))


def set_nthreads(n):
    """Threads for the ducc0 transforms and the OpenMP kernels."""
    global NTHREADS
    NTHREADS = max(1, int(n))


OPENMP_LIBS = []        # the loaded C kernels (ctypes libraries)


def _after_fork():
    """One thread in a forked process, where OpenMP regions with more hang if the parent has used OpenMP threads
    (whatever number of threads the kernels are called with: objects made in the parent keep theirs)."""
    set_nthreads(1)
    for dll in OPENMP_LIBS:
        try:
            dll.omp_set_max_active_levels(0)
        except AttributeError:              # built without OpenMP
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def nthreads():
    return NTHREADS


def cache_dir():
    """Directory for run-time build products: $HIPHI_CACHE, else ~/.cache/hiphi."""
    d = os.environ.get("HIPHI_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "hiphi")
    os.makedirs(d, exist_ok=True)
    return d
