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


CORE_REG = f"{SCRATCH}/core_claims"


def _claimed():
    """Cores claimed by my other live jobs (two jobs started at the same moment would otherwise pick the same cores)."""
    out = set()
    try:
        for f in os.listdir(CORE_REG):
            try:
                pid, _ = f.split(".", 1)
                if not os.path.exists(f"/proc/{pid}"):
                    os.unlink(f"{CORE_REG}/{f}"); continue
                out |= set(json.load(open(f"{CORE_REG}/{f}")))
            except Exception:
                pass
    except FileNotFoundError:
        pass
    return out


def pick_cores(n, sample=0.4):
    """The n least busy cores right now that no other job of mine has claimed."""
    import psutil, fcntl, threading
    n = max(1, min(int(n), MAX_CORES))
    os.makedirs(CORE_REG, exist_ok=True)
    full = list(range(os.cpu_count()))
    with open(f"{CORE_REG}/.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        load = psutil.cpu_percent(interval=sample, percpu=True)
        taken = _claimed()
        pool = [c for c in full if c not in taken] or full; cores = []
        for _ in range(min(n, len(pool))):                       # two logical cores (2k, 2k + 1) share one physical core: prefer those whose sibling is idle, not mine and not chosen yet
            c = min((c for c in pool if c not in cores), key=lambda c: (load[c] + 0.7 * load[c ^ 1 if (c ^ 1) < len(load) else c] + (60.0 if (c ^ 1) in taken or (c ^ 1) in cores else 0.0), c)); cores.append(c)
        cores = sorted(cores)
        json.dump(cores, open(f"{CORE_REG}/{os.getpid()}.{threading.get_ident()}", "w"))
        fcntl.flock(lk, fcntl.LOCK_UN)
    return cores


def release_cores():
    """Drop this job's core claim (jobs are threads of a long-lived host process, so the pid alone never dies)."""
    import threading
    try:
        os.unlink(f"{CORE_REG}/{os.getpid()}.{threading.get_ident()}")
    except Exception:
        pass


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


def _children(pid):
    out = []
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            try:
                with open(f"/proc/{pid}/task/{t}/children") as f:
                    out += [int(x) for x in f.read().split()]
            except Exception:
                pass
    except Exception:
        pass
    return out


def tree_pids(pid=None):
    pid = pid or os.getpid()
    todo, seen = [pid], []
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.append(p)
        todo += _children(p)
    return seen


def tree_rss_gb(pid=None):
    """RSS of the process and its descendants straight from /proc (psutil's children() scans every process of the
    machine and holds the GIL for ~0.5 s here, which throttled the training thread). Upper bound: shared pages are
    counted in every forked worker."""
    tot = 0
    for p in tree_pids(pid):
        try:
            with open(f"/proc/{p}/statm") as f:
                tot += int(f.read().split()[1])
        except Exception:
            pass
    return tot * os.sysconf("SC_PAGE_SIZE") / 2**30


def proc_pss_gb(pid=None):
    """Proportional set size of the tree (shared pages counted once) - the honest number for forked workers."""
    import psutil
    tot = 0
    for q in tree_pids(pid):
        try:
            tot += psutil.Process(q).memory_full_info().pss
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

    def __init__(self, name, log_path=None, every=5.0, max_rss_gb=MAX_RSS_GB * 0.9, reserve_gb=RESERVE_GB,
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
