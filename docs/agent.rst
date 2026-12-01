The ``dmx-mcp`` Agent Server
============================

``dmx-mcp`` serves dmx-learn's deterministic tools over the
`Model Context Protocol <https://modelcontextprotocol.io>`_ (MCP) on stdio.
Any MCP client can use it, including clients backed by on-premises or
open-weight models. There is no bundled chat application.

.. note::

   This is the agent MVP in progress. The server serves ``ping`` and
   ``version`` and keeps a session registry (#219, #220). The privacy filter,
   data, fit, exploration, and export tools arrive with #221 to #225.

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

Session directory
-----------------

``dmx-mcp`` keeps its state on disk, by default in ``.dmx/`` in the working
directory. Choose another location with ``--session-dir`` and the privacy level
with ``--privacy`` (``summaries``, ``aliased``, or ``full``; the default is
``summaries``, or the level already stored in the session).

.. code-block:: text

   .dmx/
     session.json              privacy level, session id
     datasets/ds_001.pkl       stored tables, with ds_001.json metadata
     schemas/sch_<hash>.json   schemas, named by content hash
     models/m_0001/            model.pkl and entry.json
     plots/                    PNG files written by plot tools
     experiment_log.jsonl      append-only record of every tool call

Restart the server on the same directory and the session is back, with every
model reloading identically. Each model entry holds the pickle, ``str(model)``,
scores, seed, schema id, dataset id, privacy level, and the id of the model it
was derived from. The experiment log has one JSON line per tool call, with the
arguments and a short summary of the result (scalars and short strings are
kept, larger values appear as their type and length). Failed calls are logged
with the error.

.. warning::

   Models and datasets are stored with :mod:`pickle`. Only open session
   directories you trust.

From Python:

.. code-block:: python

   from dmx.agent import SessionStore

   store = SessionStore(".dmx")
   entry = store.add_model(model, seed=1, scores={"bic": 123.4})
   store.lineage(entry.id)      # ancestors first
   store.load_model(entry.id)   # the same model after a restart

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

.. automodule:: dmx.agent.store
   :members:

.. automodule:: dmx.agent.privacy
   :members:

.. automodule:: dmx.agent.builtin
   :members:

.. automodule:: dmx.agent.server
   :members:
