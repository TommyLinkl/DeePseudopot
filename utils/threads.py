"""
Central CPU / thread budget for the fitting code.

Two kinds of parallelism coexist and must NOT oversubscribe the node:

  1. k-point parallelism   -- num_cores worker *processes* (an mp.Pool over the
     k-points; the primary, most efficient axis).
  2. linear-algebra threads -- the eigensolve (torch.linalg.eigh / eigvalsh) and
     BLAS, controlled per-process by torch.set_num_threads / OMP_NUM_THREADS.

The single invariant enforced everywhere is

        num_cores * blas_threads_per_worker  <=  available_cpus

so the two layers TILE the node instead of fighting over it. When num_cores==0
(serial k-point loop) a single process gets the linear-algebra threads.

Why a thread CAP (and not just available//num_cores)? Measured on a Perlmutter
CPU node (AMD EPYC 7763, complex128):
  * eigh WITH eigenvectors (the training/backward path): ~4x at 8 threads,
    ~5x at 16, then flattens -- decent up to ~16.
  * eigvalsh (eigenvalues only, the no-grad eval path): peaks ~2x at 4-8 threads
    and gets SLOWER beyond ~16.
A single eigensolve therefore never benefits from the whole node; the efficient
way to fill the node is many k-point processes, each with a MODEST thread count.
The auto policy below caps per-worker threads at LINALG_THREAD_CAP to stay in the
productive region; raise num_cores (toward the k-point count) to use more of the
node. A user can override with num_threads>0 (still clamped so the invariant
holds).

PHYSICAL vs LOGICAL CPUs. Perlmutter CPU nodes are 2-way SMT (hyperthreaded): the
OS reports 256 logical CPUs for 128 physical cores. The two logical siblings of a
core share one set of floating-point/vector units, so a compute-bound thread on
each sibling does NOT double throughput -- it contends. Budgeting against the 256
logical count therefore silently oversubscribes the 128 FP units (this is what
made the k-point pool run SLOWER than serial). available_cpus() below counts
distinct PHYSICAL cores (SMT siblings collapsed) so num_cores * threads and the
one-shot SO/NL thread count are both sized to the real compute width.

The SO/NL integral initialization is a separate, one-shot phase that runs in the
main process BEFORE any k-point worker pool exists, so it may use all available
CPUs as plain Python threads -- the numpy/scipy integral kernels release the GIL
and parallelize cleanly over k-points (see init_thread_count()).
"""
import os

# Per-worker linear-algebra thread cap for the AUTO policy. Past this, the
# Hermitian eigensolve stops scaling (see module docstring); extra node capacity
# is better spent on more k-point processes (num_cores).
LINALG_THREAD_CAP = 16


def _allowed_cpus():
    """The set of logical CPU ids this process may run on.

    Uses sched_getaffinity so a SLURM/cgroup cpuset binding (a node shared
    between jobs) is respected rather than the raw hardware count.
    """
    try:
        cpus = os.sched_getaffinity(0)
        return set(cpus) if cpus else {0}
    except (AttributeError, OSError):
        return set(range(os.cpu_count() or 1))


def _physical_core_count(cpus):
    """Number of distinct PHYSICAL cores among the given logical CPU ids, read
    from Linux sysfs topology (SMT/hyperthread siblings collapse to one core).

    A physical core is identified by (physical_package_id, core_id) -- core_id
    alone repeats across sockets, so the package id is needed. Returns None if
    the topology is unreadable for any CPU, so the caller can fall back to the
    logical count rather than guess.
    """
    cores = set()
    for c in cpus:
        base = "/sys/devices/system/cpu/cpu%d/topology" % c
        try:
            with open(base + "/physical_package_id") as f:
                pkg = f.read().strip()
            with open(base + "/core_id") as f:
                core = f.read().strip()
        except OSError:
            return None
        cores.add((pkg, core))
    return len(cores) or None


_AVAILABLE_CACHE = {}


def available_cpus(logical=False):
    """CPUs usable by this process for the compute-thread budget.

    Returns the number of distinct PHYSICAL cores by default (SMT siblings
    collapsed): on a 2-way-SMT node the OS reports 256 logical CPUs for 128
    physical cores, and running 256 compute-bound threads oversubscribes the 128
    FP units. The eigensolve, BLAS and the numpy SO/NL kernels are all
    compute-bound, so their budget must be the physical width. A SLURM/cgroup
    cpuset binding is respected (only allowed CPUs are counted). Falls back to
    the logical count if sysfs topology is unavailable. Pass logical=True for the
    raw logical-CPU count (e.g. for reporting).
    """
    key = bool(logical)
    if key in _AVAILABLE_CACHE:
        return _AVAILABLE_CACHE[key]
    cpus = _allowed_cpus()
    n_logical = max(1, len(cpus))
    if logical:
        val = n_logical
    else:
        n_phys = _physical_core_count(cpus)
        val = n_phys if n_phys else n_logical
    _AVAILABLE_CACHE[key] = val
    return val


def plan_blas_threads(num_cores, num_threads=0, available=None):
    """Linear-algebra threads per *process*, chosen so the k-point process layer
    and the BLAS/eigensolve thread layer don't oversubscribe the node.

    num_cores   : k-point worker processes (0 == serial, one process).
    num_threads : 0/<=0 means AUTO (fill evenly, capped at LINALG_THREAD_CAP);
                  a positive value is honored but clamped so num_cores*threads
                  never exceeds `available`.
    """
    if available is None:
        available = available_cpus()
    ncore = max(1, num_cores)                 # num_cores==0 -> single process
    cap = max(1, available // ncore)          # hard ceiling: no oversubscription
    if num_threads and num_threads > 0:
        return max(1, min(num_threads, cap))
    return max(1, min(cap, LINALG_THREAD_CAP))


def init_thread_count(num_threads=0, available=None):
    """Thread count for the one-shot SO/NL integral initialization.

    This phase owns the whole node (no worker pool is live yet) and the integral
    kernels release the GIL, so it scales over k-points with all CPUs. Honors an
    explicit positive num_threads, otherwise uses every available CPU.
    """
    if available is None:
        available = available_cpus()
    if num_threads and num_threads > 0:
        return max(1, min(num_threads, available))
    return available


# Holds the threadpoolctl limiter so the runtime cap it installs is not garbage
# collected (dropping the controller can restore the previous, larger limit).
_TP_LIMITER = None


def set_process_threads(n):
    """Set the linear-algebra thread count for THIS process.

    Three layers, because no single one covers every backend:
      * env vars  -- read by BLAS/OpenMP only at library INIT, so they mainly
        help freshly spawned/forked workers (inherited before their BLAS loads).
      * torch.set_num_threads -- runtime-safe; governs the ATen eigensolve/BLAS.
      * threadpoolctl -- runtime-safe; governs the ALREADY-LOADED OpenBLAS/MKL
        threadpool behind scipy.linalg.eigh (the partial ?heevr eigensolve) and
        numpy. This is the layer that actually caps the k-point workers: in a
        spawn worker scipy's BLAS is already initialized when the pool
        initializer runs, so the env vars no longer bite and only a runtime API
        can pull it back to the per-worker share. Without it, every worker's
        eigensolve grabs the whole node and the pool thrashes (slower than
        serial).
    """
    n = max(1, int(n))
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n)
    try:
        import torch
        torch.set_num_threads(n)
    except Exception:
        pass
    global _TP_LIMITER
    try:
        import threadpoolctl
        # Limit every native threadpool (blas/openmp) to n at runtime; keep the
        # controller alive so the cap persists for this process's lifetime.
        _TP_LIMITER = threadpoolctl.threadpool_limits(limits=n)
    except Exception:
        pass
    return n


def pool_worker_init(n):
    """mp.Pool initializer: pin each worker to `n` linear-algebra threads.

    This is the piece that finally lets the per-k-point eigensolve use >1 thread
    while keeping the workers, collectively, within the node budget. Must stay a
    top-level function so it is picklable by the spawn start method.
    """
    set_process_threads(n)
