"""The dmx expert agent: a deterministic tool layer served over MCP.

The tool registry in :mod:`dmx.agent.registry` has no dependency on the ``mcp``
package. The ``dmx-mcp`` server in :mod:`dmx.agent.server` needs the ``agent``
extra (``pip install dmx-learn[agent]``). :class:`~dmx.agent.session.Session`
calls the same tools from Python or Jupyter, and ``dmx chat`` (see
:mod:`dmx.agent.cli`) starts an MCP client with ``dmx-mcp`` attached.
"""

from dmx.agent.aliases import AliasMap, Replacer
from dmx.agent.builtin import default_registry, register_builtin_tools
from dmx.agent.privacy import DEFAULT_PRIVACY, PRIVACY_LEVELS
from dmx.agent.privacy_filter import PrivacyFilter
from dmx.agent.registry import ImageContent, Tool, ToolError, ToolRegistry, ToolResult
from dmx.agent.session import Session
from dmx.agent.store import DatasetEntry, ModelEntry, SessionStore, StoreError

__all__ = [
    "AliasMap",
    "PrivacyFilter",
    "Replacer",
    "Session",
    "DEFAULT_PRIVACY",
    "DatasetEntry",
    "ModelEntry",
    "PRIVACY_LEVELS",
    "SessionStore",
    "StoreError",
    "ImageContent",
    "Tool",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "default_registry",
    "register_builtin_tools",
]
