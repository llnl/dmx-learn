Command Line
============

dmx-learn installs two commands:

``dmx chat``
   starts an MCP-capable client (Claude Code, Codex, or ``mcphost``) with the
   dmx tools attached and a first message that points at your table.

``dmx-mcp``
   the server itself. It speaks the `Model Context Protocol
   <https://modelcontextprotocol.io>`_ on stdio, so any MCP client can use it.

Both need the ``agent`` extra:

.. code-block:: console

   $ pip install "dmx-learn[agent]"

The tools, the privacy levels, and the Python ``Session`` interface are
described in :doc:`agent`.

.. contents::
   :local:
   :depth: 2

``dmx chat``
------------

.. code-block:: text

   dmx chat TABLE [--client {claude,codex,mcphost}] [--session-dir DIR]
                  [--privacy {summaries,aliased,full}] [--data-root DIR]...
                  [--print-config] [-- CLIENT_ARGS...]

``dmx chat`` is a launcher. It talks to no model. It writes the MCP
configuration that attaches ``dmx-mcp`` to a client you already have, then
starts that client with a first message that names your table:

.. code-block:: console

   $ dmx chat data/malware/malware_conditional_train.csv --client claude

The first message asks the client to load the table with ``load_table``, follow
the ``dmx-agent-workflow`` skill if it is available, profile the table, agree a
schema with you, fit a baseline and a primary model, and explain the result,
without asking you to paste rows. The model never sees raw rows unless you opt in
with ``--privacy full`` (see :ref:`privacy-levels`).

Arguments and options
^^^^^^^^^^^^^^^^^^^^^

``TABLE``
   A CSV, TSV, or parquet file. It must exist.

``--client``
   Which client to start. Without it, the first of ``claude``, ``codex``, and
   ``mcphost`` found on ``PATH`` is used, and the command stops with advice if
   there is none.

``--session-dir DIR``
   Where the server keeps datasets, schemas, models, plots, exports, and the
   experiment log. Default ``.dmx`` in the working directory. The launcher also
   writes ``mcp_config.json`` there. Reuse a directory to continue a session.

``--privacy {summaries,aliased,full}``
   The privacy level of the session. Without it the level stored in the session
   directory is kept (``summaries`` for a new one).

``--data-root DIR``
   A directory ``load_table`` may read from; repeatable. The default is the
   folder that holds ``TABLE``. When you give roots, ``TABLE`` must be inside
   one of them.

``--print-config``
   Print the ``mcpServers`` JSON and the exact command, and start nothing. Use it
   to attach ``dmx-mcp`` to a client that ``dmx chat`` does not know.

``-- CLIENT_ARGS``
   Everything after ``--`` is passed to the client unchanged, for example
   ``-- -m ollama:qwen2.5``.

Clients
^^^^^^^

``claude`` (Claude Code)
   ``claude "<first message>" --mcp-config <session>/mcp_config.json``

``codex`` (Codex CLI)
   ``codex -c mcp_servers.dmx.command=... -c mcp_servers.dmx.args=...
   "<first message>"``. The command and arguments go through Codex's ``-c``
   overrides, so your Codex configuration file is not edited.

``mcphost`` (local models through Ollama)
   ``mcphost --config <session>/mcp_config.json``. ``mcphost`` has no
   first-message option here, so the launcher prints the message for you to paste.

The server is started with the interpreter that runs ``dmx``
(``python -m dmx.agent.server``), so the environment that has dmx-learn is the
one that serves the tools. Claude Code and Codex find the ``dmx-agent-workflow``
skill when you start them inside a dmx-learn checkout; elsewhere the tools still
work and the first message carries the task. Only the Claude Code and Codex
command lines were checked against those tools' own help; see :ref:`agent-limits`.

Attaching another client
^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: console

   $ dmx chat my_table.csv --client claude --print-config
   {
     "mcpServers": {
       "dmx": {
         "command": "/path/to/venv/bin/python",
         "args": ["-m", "dmx.agent.server", "--session-dir", "...", "--data-root", "..."]
       }
     }
   }
   command: "claude" "Model the table at ..." "--mcp-config" "..."

Copy the ``mcpServers`` entry into your client's MCP configuration. Any client
that can start a stdio server works, including clients for on-premises and
open-weight models.

``dmx-mcp``
-----------

.. code-block:: text

   dmx-mcp [--session-dir DIR] [--privacy {summaries,aliased,full}]
           [--data-root DIR]...

``--session-dir DIR``
   Session directory (default ``.dmx``). The server reloads it on restart:
   datasets, schemas, models, and the experiment log come back unchanged.

``--privacy LEVEL``
   Set the privacy level. Without it the stored level is kept, and a new session
   uses ``summaries``.

``--data-root DIR``
   Directory that ``load_table`` may read; repeatable. Default: the working
   directory.

Stdout is the protocol channel, so the server never prints to it and logs only to
stderr. To attach it by hand, register it with your client as a stdio server:

.. code-block:: console

   $ claude mcp add dmx -- dmx-mcp --data-root /path/to/data

Other registration examples (Claude Desktop, ``mcphost``) are in :doc:`agent`.

Checking the install
--------------------

.. code-block:: console

   $ dmx chat --help
   $ python - <<'PY'
   from dmx.agent import Session
   print(Session("/tmp/dmx_check").tools())
   PY

The second command lists the seventeen tools. If it raises an ``ImportError``
that names an extra, install it with ``pip install "dmx-learn[agent]"``.
