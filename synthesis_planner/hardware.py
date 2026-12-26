"""Hardware inspection and explicit GPU requirement enforcement."""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import asdict, dataclass, field


class GPUUnavailableError(RuntimeError):
    """Raised when a GPU-mandatory computation is requested without a usable CUDA device."""


@dataclass
class HardwareReport:
    platform: str
    python: str
    cpu_count: int
    ram_gb: float | None
    disk_free_gb: float
    torch_version: str | None = None
    cuda_available: bool = False
    cuda_version: str | None = None
    gpus: list[dict] = field(default_factory=list)
    slurm_available: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _ram_gb() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024**2
    except OSError:
        return None
    return None


def inspect_hardware(path: str = ".") -> HardwareReport:
    report = HardwareReport(
        platform=platform.platform(),
        python=platform.python_version(),
        cpu_count=os.cpu_count() or 0,
        ram_gb=_ram_gb(),
        disk_free_gb=shutil.disk_usage(path).free / 1024**3,
        slurm_available=shutil.which("sbatch") is not None,
    )
    try:
        import torch
    except ImportError:
        return report
    report.torch_version = torch.__version__
    report.cuda_available = torch.cuda.is_available()
    report.cuda_version = torch.version.cuda
    if report.cuda_available:
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            report.gpus.append({
                "index": i,
                "name": props.name,
                "total_gb": total / 1024**3,
                "free_gb": free / 1024**3,
                "compute_capability": f"{props.major}.{props.minor}",
                "bf16_supported": torch.cuda.is_bf16_supported(),
            })
    return report


def require_cuda():
    """Return the CUDA torch device or raise. Never silently fall back to CPU."""
    import torch

    if not torch.cuda.is_available():
        raise GPUUnavailableError(
            "A CUDA-capable GPU is required for this computation but none is available "
            "to PyTorch. Refusing to fall back to CPU."
        )
    return torch.device("cuda")
