"""The installed dmx-learn version, shared by the agent modules."""

from __future__ import annotations

import importlib.metadata


def dmx_version() -> str:
    """Return the installed dmx-learn version, or ``"unknown"`` from a checkout."""
    try:
        return importlib.metadata.version("dmx-learn")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"
