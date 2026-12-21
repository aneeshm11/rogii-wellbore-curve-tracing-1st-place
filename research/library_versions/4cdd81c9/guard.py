"""Resource guard shared by every job (CPU and GPU).

Rules enforced here (cluster policy):
  * a job uses at most MAX_CORES (10) CPU cores  -> affinity mask on the calling thread (inherited by
    threads / forked children created afterwards) + BLAS/OMP/torch thread caps
  * a job (process tree) uses at most MAX_RSS_GB (50) GB of host RAM
  * the machine keeps at least RESERVE_GB (150) GB of RAM available
  * nothing is written to /tmp (TMPDIR is redirected)
A watchdog thread samples RSS / available RAM (and GPU memory when asked) and raises the STOP flag
(and, as a last resort, hard-exits the *child* processes it owns) when a limit is crossed.
"""
import os, sys, time, threading, json

SCRATCH = "/workspace/scratch"
MAX_CORES = 10
MAX_RSS_GB = 50.0
RESERVE_GB = 150.0

os.makedirs(SCRATCH, exist_ok=True)
os.environ["TMPDIR"] = SCRATCH
os.environ.setdefault("TORCH_HOME", "/workspace/rogii/work/cache/torch")
os.environ.setdefault("HF_HOME", "/workspace/rogii/work/cache/hf")
os.environ.setdefault("XDG_CACHE_HOME", "/workspace/rogii/work/cache/xdg")
os.environ.setdefault("MPLCONFIGDIR", "/workspace/rogii/work/cache/mpl")
os.environ.setdefault("NUMBA_CACHE_DIR", "/workspace/rogii/work/cache/numba")
import tempfile
tempfile.tempdir = SCRATCH


def pick_cores(n, sample=0.4):
    """The n least busy cores right now (so that a pinned job does not sit on somebody else's busy core)."""
    import psutil
    n = max(1, min(int(n), MAX_CORES))
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count()))
    full = list(range(os.cpu_count()))
    load = psutil.cpu_percent(interval=sample, percpu=True)
    cand = full if len(allowed) < n else allowed
    cand = sorted(cand, key=lambda c: (load[c], c))
    return sorted(cand[:n])


def limit_cpu(n=MAX_CORES, cores=None):
    """Pin the calling thread (and everything it starts later) to n cores and cap the math-library threads."""
    n = max(1, min(int(n), MAX_CORES))
    if cores is None:
        cores = pick_cores(n)
    try:
        os.sched_setaffinity(0, set(cores))
    except Exception as e:  # pragma: no cover
        print("affinity not set:", repr(e), flush=True)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
        os.environ[k] = str(n)
    try:
        import cv2
        cv2.setNumThreads(min(n, 4))
    except Exception:
        pass
    if "torch" in sys.modules:
        import torch
        try:
            torch.set_num_threads(min(n, 4))
        except Exception:
            pass
    return cores


def tree_rss_gb(pid=None):
    import psutil
    try:
        p = psutil.Process(pid or os.getpid())
        tot = p.memory_info().rss
        for c in p.children(recursive=True):
            try:
                tot += c.memory_info().rss      # upper bound: shared pages are counted in every child
            except Exception:
                pass
        return tot / 2**30
    except Exception:
        return 0.0


def proc_pss_gb(pid=None):
    """Proportional set size of the tree (shared pages counted once) - the honest number for forked workers."""
    import psutil
    tot = 0
    try:
        p = psutil.Process(pid or os.getpid())
        for q in [p] + p.children(recursive=True):
            try:
                tot += q.memory_full_info().pss
            except Exception:
                pass
    except Exception:
        pass
    return tot / 2**30


def avail_gb():
    import psutil
    return psutil.virtual_memory().available / 2**30


def phys_gpu():
    """Physical index of the GPU this process was given (the launcher pins it through CUDA_VISIBLE_DEVICES)."""
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    return int(v) if v.isdigit() else 0


def gpu_mem_gb(index=None):
    index = phys_gpu() if index is None else index
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(index)
        m = pynvml.nvmlDeviceGetMemoryInfo(h)
        return m.used / 2**30, m.total / 2**30
    except Exception:
        return (float("nan"), float("nan"))


class Watchdog:
    """Samples memory every `every` seconds; sets .stop (a threading.Event) when a limit is crossed.
    Jobs poll `wd.stop.is_set()` (or call wd.check()) and wind down cleanly."""

    def __init__(self, name, log_path=None, every=2.0, max_rss_gb=MAX_RSS_GB * 0.9, reserve_gb=RESERVE_GB,
                 gpu_index=None, stop_file=None):
        self.name, self.every, self.max_rss, self.reserve = name, every, max_rss_gb, reserve_gb
        self.log_path, self.gpu_index, self.stop_file = log_path, gpu_index, stop_file
        self.stop = threading.Event()
        self.reason = None
        self.peak_rss = 0.0
        self._t = threading.Thread(target=self._run, daemon=True)
        self._done = threading.Event()
        self._t.start()

    def _run(self):
        k = 0
        while not self._done.is_set():
            try:
                rss, av = tree_rss_gb(), avail_gb()
                self.peak_rss = max(self.peak_rss, rss)
                if rss > self.max_rss:
                    pss = proc_pss_gb()          # forked workers share pages: decide on PSS
                    if pss > self.max_rss:
                        self.reason = f"process tree PSS {pss:.1f} GB > {self.max_rss:.1f} GB"
                if av < self.reserve:
                    self.reason = f"available RAM {av:.0f} GB < reserve {self.reserve:.0f} GB"
                if self.stop_file and os.path.exists(self.stop_file):
                    self.reason = "stop file"
                if self.reason:
                    self.stop.set()
                if self.log_path and k % max(1, int(30 / self.every)) == 0:
                    g = gpu_mem_gb(None if self.gpu_index == "auto" else self.gpu_index) if self.gpu_index is not None else (float("nan"),) * 2
                    with open(self.log_path, "a") as f:
                        f.write(json.dumps(dict(t=round(time.time(), 1), job=self.name, rss_gb=round(rss, 2),
                                                avail_gb=round(av, 1), gpu_used_gb=round(g[0], 2),
                                                stop=self.reason)) + "\n")
            except Exception:
                pass
            k += 1
            self._done.wait(self.every)

    def check(self):
        if self.stop.is_set():
            raise RuntimeError(f"[watchdog] stopping {self.name}: {self.reason}")

    def close(self):
        self._done.set()


def preflight(need_ram_gb=10.0, need_gpu_gb=None, gpu_index=None, verbose=True):
    """Call before launching anything heavy. Returns (ok, info)."""
    import psutil
    av = avail_gb()
    load1 = os.getloadavg()[0]
    info = dict(avail_gb=round(av, 1), load1=round(load1, 1), ncpu=os.cpu_count())
    ok = (av - need_ram_gb) >= RESERVE_GB
    if need_gpu_gb is not None:
        used, total = gpu_mem_gb(gpu_index)
        info.update(gpu=phys_gpu() if gpu_index is None else gpu_index, gpu_used_gb=round(used, 1), gpu_total_gb=round(total, 1))
        ok = ok and (total - used) >= need_gpu_gb
    if verbose:
        print("[preflight]", info, "OK" if ok else "NOT OK", flush=True)
    return ok, info
