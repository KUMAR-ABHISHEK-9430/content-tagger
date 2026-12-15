"""Pick a torch device."""

from __future__ import annotations


def pick_device(pref: str = "auto") -> str:
    """``cuda`` if asked for or available under ``auto``, else ``cpu``."""
    import torch

    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return pref


def fp16_ok(device: str) -> bool:
    """Half precision only pays off on Volta/Turing or newer; Pascal GTX cards run it slowly."""
    import torch

    return device == "cuda" and torch.cuda.get_device_capability()[0] >= 7
