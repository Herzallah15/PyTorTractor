"""Selection of the torch device."""

import platform
import warnings
from typing import Optional

import torch


def get_best_device(
    use_gpu: bool = True, device_id: Optional[int] = None, verbose: bool = False, cplx128=True
) -> torch.device:
    """The torch device to use: CUDA if available, else Apple MPS (only without complex128),
    else the CPU.  ``verbose=True`` prints which device was chosen and why."""
    if not use_gpu:
        device = torch.device("cpu")
        if verbose:
            print(f"Using CPU (GPU usage disabled)")
        return device
    if torch.cuda.is_available():
        if device_id is not None:
            if device_id >= torch.cuda.device_count():
                warnings.warn(f"GPU device {device_id} not available. Using GPU 0 instead.")
                device_id = 0
            device = torch.device(f"cuda:{device_id}")
        else:
            device = torch.device("cuda")
        if verbose:
            gpu_name = torch.cuda.get_device_name(device)
            gpu_count = torch.cuda.device_count()
            memory_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
            print(f"Using NVIDIA GPU: {gpu_name}")
            print(f"Device: {device} ({gpu_count} GPU(s) available)")
            print(f"Memory: {memory_gb:.1f} GB")
        return device
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        try:
            test_tensor = torch.zeros(1, device="mps")
            del test_tensor
            if cplx128:
                if verbose:
                    print(
                        "Apple MPS backend detected, but CPU is in use (due to complex128 support)."
                    )
                return torch.device("cpu")
            else:
                device = torch.device("mps")
                if verbose:
                    print(f"Using Apple Silicon GPU (MPS)")
                    print(f"Device: {device}")
                    print(f"System: {platform.machine()}")
                return device
        except Exception as e:
            warnings.warn(f"MPS available but not functional: {e}. Falling back to CPU.")
    device = torch.device("cpu")
    if verbose:
        print(f"Using CPU")
        print(f"Reason: No compatible GPU found or GPU unavailable")
        print(f"System: {platform.system()} {platform.machine()}")
        system = platform.system().lower()
        if system in ["linux", "windows"]:
            print(
                f"For NVIDIA GPU support, install: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
            )
        elif system == "darwin":
            print(
                f"For Apple Silicon GPU support, ensure macOS 12.3+ and install: pip install torch torchvision torchaudio"
            )
    return device
