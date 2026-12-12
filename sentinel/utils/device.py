"""Mandatory device guard (see implementation plan Section 3.4).

This project MUST run on the GPU. Every entry-point script calls get_device()
FIRST and fails loudly if CUDA is unavailable — there is no CPU fallback.
"""
import torch


def get_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not available. This project MUST run on the GPU. "
            "Do not run on CPU. Check the remote host / conda env."
        )
    return torch.device("cuda")


def assert_cuda() -> None:
    """Loud pre-flight check used by CLI entry points before any work."""
    dev = get_device()
    name = torch.cuda.get_device_name(0)
    print(f"[device] CUDA OK -> {name} ({dev})")
