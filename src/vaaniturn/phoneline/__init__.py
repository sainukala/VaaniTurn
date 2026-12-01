"""Phone-line simulator: makes clean speech sound like a real Indian phone call."""

from .chain import Degraded, PhoneLineConfig, degrade, get_preset, presets

__all__ = ["Degraded", "PhoneLineConfig", "degrade", "get_preset", "presets"]
