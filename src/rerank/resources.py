"""Preflight and per-workload memory calibration."""

import platform
import random
import time
import math
from pathlib import Path
import psutil
from .artifacts import atomic, encode, digest

BATCHES = {
    "products": (1, 4, 8, 16, 32, 64, 128, 256),
    "queries": (1, 4, 8, 16, 32, 64, 128, 256),
    "offline": (1, 4, 8, 16, 32, 64, 128),
    "live": (1, 2, 4, 8, 16, 20, 40),
    "mlp": tuple(2**i for i in range(9)),
    "attention": tuple(2**i for i in range(7)),
}


class CapacityError(RuntimeError):
    pass


def configure(seed=42, fixture=False):
    import numpy as np
    import torch
    import optuna

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if not fixture:
        import faiss

        faiss.omp_set_num_threads(2)
    return optuna.samplers.TPESampler(seed=seed)


def sample_memory():
    import torch

    mem = psutil.virtual_memory()
    total, used = mem.total, mem.total - mem.available
    for base, limit, current in [
        ("/sys/fs/cgroup", "memory.max", "memory.current"),
        ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes"),
    ]:
        p = Path(base) / limit
        if p.exists() and p.read_text().strip().isdigit():
            cap = int(p.read_text())
            if cap < total:
                total, used = cap, int((Path(base) / current).read_text())
    process = psutil.Process()
    rss = 0
    try:
        children = process.children(recursive=True)
    except (psutil.AccessDenied, PermissionError):
        children = []
    for proc in [process, *children]:
        try:
            rss += proc.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    free, gpu = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
    return dict(
        ram=total,
        used=used,
        rss=rss,
        gpu=gpu,
        occupied=gpu - free,
        peak=torch.cuda.max_memory_reserved() if gpu else 0,
    )


def environment():
    import torch
    import subprocess

    gpu = torch.cuda.is_available()
    driver = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
        if gpu
        else None
    )
    return dict(
        os=platform.platform(),
        python=platform.python_version(),
        cpu=platform.machine(),
        threads=2,
        workers=0,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        driver=driver,
        gpu=torch.cuda.get_device_name() if gpu else None,
        memory=sample_memory(),
    )


def fits(sample, extra_ram=0, extra_gpu=0):
    return (
        sample["used"] + 1.1 * extra_ram <= sample["ram"] * 0.8
        and sample["occupied"] + 1.1 * extra_gpu <= sample["gpu"] * 0.85
    )


def calibrate(
    stage,
    profile,
    measure,
    path,
    sample=sample_memory,
    clock=time.perf_counter,
    sync=None,
):
    """measure(size) runs one matched pass and returns per-query durations or None.
    It must raise ValueError on parity or finite-gradient failure.
    """
    import torch

    sync = sync or (
        torch.cuda.synchronize if torch.cuda.is_available() else lambda: None
    )
    attempts = []
    best = None
    key = digest(stage, profile)
    for size in BATCHES[stage]:
        before = sample()
        row = {"size": size, "status": "running"}
        attempts.append(row)
        try:
            durations = []
            values = []
            peak_ram = peak_gpu = 0
            for i in range(5):
                if not fits(sample(), peak_ram, peak_gpu):
                    raise CapacityError("memory budget")
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                sync()
                start = clock()
                times = measure(size)
                sync()
                elapsed = clock() - start
                after = sample()
                peak_ram = max(peak_ram, after["used"] - before["used"])
                peak_gpu = max(
                    peak_gpu, max(after["occupied"], after["peak"]) - before["occupied"]
                )
                row.update(ram_delta=peak_ram, gpu_delta=peak_gpu)
                if not fits(before, peak_ram, peak_gpu):
                    raise CapacityError("memory budget")
                if i >= 2:
                    durations.append(elapsed)
                    if times is not None:
                        values.extend(times)
            cost = (
                sorted(values)[math.ceil(0.95 * len(values)) - 1]
                if stage == "live"
                else sum(durations) / 3
            )
            if not math.isfinite(cost) or cost <= 0:
                raise ValueError("invalid timing")
            row.update(status="verified", cost=cost)
            best = min(best or (cost, size), (cost, size))
        except (CapacityError, MemoryError, torch.OutOfMemoryError) as e:
            row.update(status="capacity", reason=str(e))
            torch.cuda.empty_cache()
            break
        except ValueError as e:
            row.update(status="invalid", reason=str(e))
        finally:
            atomic(
                path,
                encode(
                    dict(
                        key=key,
                        stage=stage,
                        profile=profile,
                        attempts=attempts,
                        chosen=best[1] if best else None,
                    )
                ),
            )
    if best is None:
        raise CapacityError("no feasible batch")
    return best[1]


def retry_offline(stage, size, work, checkpoint, timed=False):
    import torch

    while True:
        try:
            if not fits(sample_memory()):
                raise CapacityError("memory budget")
            return work(size)
        except (MemoryError, CapacityError, torch.OutOfMemoryError) as e:
            checkpoint()
            torch.cuda.empty_cache()
            smaller = [n for n in BATCHES[stage] if n < size]
            if timed or not smaller:
                raise CapacityError("pause and restore verified units") from e
            size = smaller[-1]
