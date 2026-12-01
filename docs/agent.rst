The ``dmx-mcp`` Agent Server
============================

``dmx-mcp`` serves dmx-learn's deterministic tools over the
`Model Context Protocol <https://modelcontextprotocol.io>`_ (MCP) on stdio.
Any MCP client can use it, including clients backed by on-premises or
open-weight models. There is no bundled chat application.

.. note::

   This is the scaffold (#219). It serves ``ping`` and ``version`` only. The
   data, fit, exploration, and export tools arrive with the rest of the agent
   MVP (#220 to #225).

Install
-------

.. code-block:: console

   $ pip install "dmx-learn[agent]"

   # or, from a source checkout
   $ poetry install -E agent

Check that the server starts and lists its tools with any MCP client, or from
Python:

.. code-block:: python

   import asyncio
   from mcp import Client, StdioServerParameters

   async def main():
       params = StdioServerParameters(command="dmx-mcp")
       async with Client(params) as client:
           print([t.name for t in (await client.list_tools()).tools])

   asyncio.run(main())

Stdout is the protocol channel. Tools never print to it, and ``dmx-mcp`` logs
only to stderr.

Claude Code
-----------

.. code-block:: console

   $ claude mcp add dmx -- dmx-mcp

If ``dmx-mcp`` is installed in a virtual environment, give the full path to the
script (``which dmx-mcp``).

Claude Desktop
--------------

Add the server to ``claude_desktop_config.json`` and restart the app:

.. code-block:: json

   {
     "mcpServers": {
       "dmx": {
         "command": "/path/to/venv/bin/dmx-mcp",
         "args": []
       }
     }
   }

Local models
------------

Any MCP client that can launch a stdio server works. For example,
`mcphost <https://github.com/mark3labs/mcphost>`_ connects Ollama models to MCP
servers. Its config file uses the same shape as the Claude Desktop entry above:

.. code-block:: json

   {
     "mcpServers": {
       "dmx": {"command": "/path/to/venv/bin/dmx-mcp", "args": []}
     }
   }

Then run it with a model that supports tool calling, for example
``mcphost --config dmx.json -m ollama:qwen2.5``. Check your client's
documentation for the current flags.

Writing a tool
--------------

A tool has a name, a JSON input schema, and a deterministic handler. The
registry does not depend on the ``mcp`` package.

.. code-block:: python

   from dmx.agent import Tool, ToolRegistry, ToolResult

   registry = ToolRegistry()
   registry.register(
       Tool(
           name="double",
           description="Double an integer.",
           input_schema={
               "type": "object",
               "properties": {"x": {"type": "integer"}},
               "required": ["x"],
               "additionalProperties": False,
           },
           handler=lambda args: ToolResult(data={"y": 2 * args["x"]}),
       )
   )
   registry.call("double", {"x": 4}).data   # {'y': 8}

Every tool that returns dataset-derived values passes through the registry's
output filter, which becomes the privacy filter in #221. A tool that returns no
such values must say so with ``returns_data=False``.

API
---

.. automodule:: dmx.agent.registry
   :members:

.. automodule:: dmx.agent.builtin
   :members:

.. automodule:: dmx.agent.server
   :members:
