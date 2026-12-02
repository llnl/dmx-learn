"""Privacy levels for agent sessions (decision D8).

This module names the levels and validates them. The output filter that
enforces them in every tool result is :class:`dmx.agent.privacy_filter.PrivacyFilter`;
the alias map for ``aliased`` is :class:`dmx.agent.aliases.AliasMap`.
"""

from __future__ import annotations

from typing import Tuple

PRIVACY_LEVELS: Tuple[str, ...] = ("summaries", "aliased", "full")
DEFAULT_PRIVACY = "summaries"


def check_privacy(level: str) -> str:
    """Validate a privacy level.

    Args:
        level: One of :data:`PRIVACY_LEVELS`.

    Returns:
        The same level.

    Raises:
        ValueError: If ``level`` is not a known privacy level.
    """
    if level not in PRIVACY_LEVELS:
        raise ValueError(
            f"Unknown privacy level {level!r}; choose one of {PRIVACY_LEVELS}."
        )
    return level
