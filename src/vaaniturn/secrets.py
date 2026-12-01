"""Read API keys without ever putting them in files, logs or chat.

Order: an environment variable, then the macOS Keychain. To store a key in the Keychain
(Terminal prompts for it, nothing is echoed or saved in shell history):

    security add-generic-password -a "$USER" -s vaaniturn-sarvam -w
"""

from __future__ import annotations

import os
import subprocess


def get_secret(service: str, env: str | None = None) -> str:
    if env and os.environ.get(env):
        return os.environ[env]
    try:
        out = subprocess.run(["security", "find-generic-password", "-s", service, "-w"],
                             capture_output=True, text=True, check=True)
        if out.stdout.strip():
            return out.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    raise RuntimeError(f"No key found: set {env or 'an environment variable'} or store it in the Keychain as "
                       f"'{service}' (security add-generic-password -a \"$USER\" -s {service} -w)")
