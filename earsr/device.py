"""Prefer the GPU; when the GPU runs out of memory, run on the CPU and retry the GPU after a while.

Used for inference steps (model scoring, perceptual metrics) on machines with a shared
GPU: one out-of-memory error does not kill the process, and the return to the GPU is automatic
once it is free again. Not used for training (dozens of times slower on the CPU) and not for latency
measurement (numbers from two devices are not comparable).

Only out-of-memory errors are caught; all other errors are raised as usual.
"""
from __future__ import annotations

import contextlib
import time
from typing import Callable

import torch

_OOM_TYPES = tuple({t for t in (getattr(torch, "OutOfMemoryError", None),
                                getattr(torch.cuda, "OutOfMemoryError", None)) if t is not None})


def is_oom(e: BaseException) -> bool:
    """True if ``e`` is an out-of-memory error of the device (including CUDA's RuntimeError form)."""
    return isinstance(e, _OOM_TYPES) or (isinstance(e, RuntimeError) and "out of memory" in str(e).lower())


@contextlib.contextmanager
def full_precision():
    """Disable TF32 inside the block: all scoring (inference, validation, metrics) runs in full FP32.

    On Ampere and later GPUs, PyTorch runs convolutions in TF32 by default (10-bit mantissa). Measured on an
    RTX 3080 with real AMI images: GPU output differs from the CPU by 3.4e-4 with TF32 on and 1.6e-6 with it off. With TF32 off
    during scoring, GPU numbers match the CPU, and images that have to run on the CPU (GPU out of memory) do not differ from the rest.
    Training steps are not inside this block, so they keep PyTorch's default.
    """
    old = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old


def free_gpu_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def describe_device(device: str, on_oom: str = "if it runs out of memory, run on the CPU for a while and return to the GPU") -> str:
    """One line telling which device a run will use (printed at the top of scripts)."""
    device = str(device)
    if not device.startswith("cuda"):
        if torch.cuda.is_available():
            return f"device: {device} (the machine has a GPU but it was not selected)"
        return f"device: {device}. WARNING: torch sees no GPU, everything runs on the CPU"
    try:
        idx = torch.device(device).index or 0
        free, total = torch.cuda.mem_get_info(idx)
        return (f"device: {device} ({torch.cuda.get_device_name(idx)}, free {free / 2 ** 30:.1f} / "
                f"{total / 2 ** 30:.1f} GB); {on_oom}")
    except Exception as e:  # the GPU could not be queried (e.g. so full that no context can be created)
        return f"device: {device} (GPU state not available: {type(e).__name__}); {on_oom}"


class GpuFirst:
    """Keep an object (model, metric) on the primary device and, when needed, a copy on the CPU.

    ``factory(device)`` builds the object on ``device``. ``run(call)`` calls
    ``call(obj, device)`` on the primary device; if it runs out of memory (while building or calling),
    it calls again on the CPU and waits ``retry_s`` seconds before trying the primary device again. The wait
    doubles after each failed retry, up to ``max_retry_s``; one successful run on the primary device
    resets it to ``retry_s``.

    ``call`` must return values that no longer live on the device (numbers, numpy arrays, CPU tensors).
    """

    def __init__(self, factory: Callable[[str], object], device: str = "cpu", retry_s: float = 15.0,
                 max_retry_s: float = 240.0, name: str = "", clock: Callable[[], float] = time.monotonic,
                 log: Callable[[str], None] | None = print):
        self.factory = factory
        self.primary = str(device)
        self.single = self.primary == "cpu"
        self.retry_s, self.max_retry_s = float(retry_s), float(max_retry_s)
        self.name = name
        self.clock, self.log = clock, log
        self._obj: dict = {}
        self._wait = self.retry_s
        self._next_try = float("-inf")
        self._on_cpu = False
        self.last_device: str | None = None
        self.calls = {"primary": 0, "cpu": 0}
        self.fallbacks = 0

    def _get(self, device: str):
        if device not in self._obj:
            self._obj[device] = self.factory(device)
        return self._obj[device]

    def _say(self, msg: str) -> None:
        if self.log is not None:
            self.log(f"[device] {self.name + ': ' if self.name else ''}{msg}")

    def warm(self) -> "GpuFirst":
        """Build the object now (on the primary device, or the CPU if out of memory) so that loading errors show early."""
        self.run(lambda obj, device: None, _count=False)
        return self

    def run(self, call: Callable[[object, str], object], _count: bool = True):
        if not self.single and self.clock() >= self._next_try:
            failed = False
            try:
                out = call(self._get(self.primary), self.primary)
            except Exception as e:
                if not is_oom(e):
                    raise
                failed = True
            # Leave the except block before cleaning up: the error variable holds the call frames, and so the GPU tensors.
            if not failed:
                if self._on_cpu:
                    self._say(f"{self.primary} is usable again, returning to {self.primary}")
                self._on_cpu, self._wait = False, self.retry_s
                self.last_device = self.primary
                self.calls["primary"] += _count
                return out
            free_gpu_cache()
            self.fallbacks += 1
            self._next_try = self.clock() + self._wait
            self._say(f"{self.primary} is out of memory, running on the CPU; retrying {self.primary} in {self._wait:.0f} seconds")
            self._wait = min(self._wait * 2, self.max_retry_s)
            self._on_cpu = True
        out = call(self._get("cpu"), "cpu")
        self.last_device = "cpu"
        self.calls["cpu"] += _count
        return out
