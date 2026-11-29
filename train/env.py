"""Machine and library versions, stored in every log and recording (README, "Recording format": env)."""
from __future__ import annotations

import contextlib
import os
import platform
import sys
from functools import lru_cache


@contextlib.contextmanager
def cpu_only():
    """Training always runs on CPU, whatever the runtime (round_time_s is a CPU cost). Inside this block
    CUDA_VISIBLE_DEVICES is "" (inherited by the Ray client actors, which also get num_gpus 0) and torch's
    default device is cpu; both are restored afterwards, so attacks run later in the same process (or its
    subprocesses) can still use a GPU. Only the attacks pick a device (attacks.aux_gradients.attack_device)."""
    import torch
    old_env, old_dev = os.environ.get("CUDA_VISIBLE_DEVICES"), torch.get_default_device()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_default_device("cpu")
    try:
        yield
    finally:
        torch.set_default_device(old_dev)
        if old_env is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old_env


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


@lru_cache(maxsize=1)
def machine_info() -> dict:
    """{python, flwr, torch, cpu_model, cpu_cores, gpu_visible}: plain str/int/bool values, so it
    survives torch.load(weights_only=True) and json."""
    import flwr
    import torch
    return {
        "python": str(platform.python_version()),
        "flwr": str(flwr.__version__),
        "torch": str(torch.__version__),
        "cpu_model": _cpu_model(),
        "cpu_cores": int(os.cpu_count() or 0),
        "gpu_visible": bool(torch.cuda.is_available()),
    }


if __name__ == "__main__":
    print(machine_info(), file=sys.stdout)
