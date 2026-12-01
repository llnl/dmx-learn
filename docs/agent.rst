The ``dmx-mcp`` Agent Server
============================

``dmx-mcp`` serves dmx-learn's deterministic tools over the
`Model Context Protocol <https://modelcontextprotocol.io>`_ (MCP) on stdio.
Any MCP client can use it, including clients backed by on-premises or
open-weight models. There is no bundled chat application.

.. note::

   This is the agent MVP in progress. The server serves ``ping`` and
   ``version``, keeps a session registry, enforces the privacy levels, and
   offers the data, fit, exploration, and export tools (#219 to #225), and
   ships the skills that drive them (#226), the ``dmx chat`` launcher, and
   the ``Session`` class for Python and Jupyter (#227).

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

Starting a chat with ``dmx chat``
---------------------------------

``dmx chat`` is a thin launcher. It talks to no model itself: it writes the MCP
configuration that attaches ``dmx-mcp`` to a client you already have, then
starts that client with a first message that points at your table.

.. code-block:: console

   $ dmx chat data/malware/malware_conditional_train.csv --client claude
   $ dmx chat data/malware/malware_conditional_train.csv --client codex
   $ dmx chat my_table.csv --client mcphost -- -m ollama:qwen2.5

``claude`` (Claude Code)
   ``claude "<first message>" --mcp-config <session>/mcp_config.json``

``codex`` (Codex CLI)
   ``codex -c mcp_servers.dmx.command=... -c mcp_servers.dmx.args=...
   "<first message>"``

``mcphost`` (Ollama models)
   ``mcphost --config <session>/mcp_config.json``. It has no first-message
   option here, so the launcher prints the message for you to paste.

Without ``--client`` the first of ``claude``, ``codex``, and ``mcphost`` found on
``PATH`` is used. Arguments after ``--`` go to the client. Options: ``--session-dir``
(default ``.dmx``), ``--privacy``, and ``--data-root`` (repeatable; default is the
table's folder, and the table must be inside one). ``--print-config`` prints the
``mcpServers`` JSON and the command and starts nothing. Use it to attach
``dmx-mcp`` to any other MCP client by hand.

The server runs with the interpreter that runs ``dmx``, so the ``agent`` extra
must be installed in it. The ``dmx-agent-workflow`` skill loads in Claude Code
and Codex when you start them inside a dmx-learn checkout; the first message
works without it.

``Session`` in Python and Jupyter
---------------------------------

:class:`dmx.agent.Session` calls the same tools without a model or MCP client.
It opens a session directory, applies the same privacy filter, and writes the
same experiment log, so a notebook and an agent leave the same record. Each tool
is a method that takes keyword arguments and returns its data dictionary, or
raises :class:`~dmx.agent.ToolError`.

.. code-block:: python

   from dmx.agent import Session

   s = Session(".dmx", data_roots=["data"])
   ds = s.load_table(path="data/malware/malware_conditional_train.csv")["dataset_id"]
   schema = s.propose_schema(dataset_id=ds)["schema_id"]
   model = s.fit_model(dataset_id=ds, schema_id=schema, structure="mixture", k=3)
   s.cluster_summary(model_id=model["model_id"])
   s.show()          # in a Jupyter cell: draws the plot (needs IPython)

``s.call("fit_model", ...)`` is the same call by name, ``s.tools()`` lists the
tools, ``s.last`` holds the latest full result with its images, and
``s.privacy`` reads or sets the level. The notebook
``notebooks/dmx_agent_session.ipynb`` walks the whole chain: load, profile,
schema, baseline and primary models, comparison, exploration, and export. A test
runs it.

Session directory
-----------------

``dmx-mcp`` keeps its state on disk, by default in ``.dmx/`` in the working
directory. Choose another location with ``--session-dir`` and the privacy level
with ``--privacy`` (``summaries``, ``aliased``, or ``full``; the default is
``summaries``, or the level already stored in the session).

.. code-block:: text

   .dmx/
     session.json              privacy level, session id
     aliases.json              alias map for the aliased privacy level
     datasets/ds_001.pkl       stored tables, with ds_001.json metadata
     schemas/sch_<hash>.json   schemas, named by content hash
     models/m_0001/            model.pkl and entry.json
     plots/                    PNG files written by plot tools
     exports/                  scripts written by export_code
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

Data tools
----------

With a session (``dmx-mcp`` always has one) the server also registers four
tools for getting data in and a schema out. They work on ids the session
hands back, and every result passes through the privacy filter.

``load_table(path, name=None)``
   Read a CSV, TSV, or parquet file into the session; returns ``dataset_id``
   and the column names. It reads only inside the allowed data roots: the
   working directory by default, or the directories given with
   ``dmx-mcp --data-root DIR`` (repeatable).

``profile_table(dataset_id, schema_id=None)``
   Per column: missing count and rate, distinct count, numeric summaries
   (mean, std, quartiles, extremes), category counts, and item counts for
   list-like columns. Category counts appear only for fields with at most 20
   distinct values that are not ``sensitive`` or ``id``, and extremes of a
   ``sensitive`` numeric field are left out. Pass ``schema_id`` so the profile
   knows each field's role and sensitivity.

``propose_schema(dataset_id)``
   Infer a role for every column, with the reason and the candidate model
   families (:func:`dmx.tabular.infer_schema`). The schema is stored and its
   ``schema_id`` returned.

``update_schema(schema_id, edits)``
   Each edit names a ``field`` and any of ``role``, ``family`` (``null``
   clears it), ``candidates``, ``sensitive``, ``optional``, ``ignore``, and
   ``drop``. Either every edit applies or none does. Schemas are stored by
   content hash, so the result has a new ``schema_id`` and the old one stays
   valid (``parent_schema_id`` links them). Edits persist with the session.

At the ``aliased`` level the client sees ``col_N`` tokens and passes them back
as field names; the server turns them into real names before a tool runs.

.. code-block:: python

   from dmx.agent import PrivacyFilter, SessionStore, default_registry

   store = SessionStore(".dmx")
   registry = default_registry(
       observer=store.record_call, privacy=PrivacyFilter(store), store=store
   )
   ds = registry.call("load_table", {"path": "data.csv"}).data["dataset_id"]
   schema = registry.call("propose_schema", {"dataset_id": ds}).data
   registry.call(
       "update_schema",
       {"schema_id": schema["schema_id"],
        "edits": [{"field": "patient", "sensitive": True}]},
   )

Fit tools
---------

Three more tools fit and rank models. They wrap existing drivers and decide
nothing: the LLM chooses the structure, ``k``, and restarts, and the tools run
them quietly, score the fit, and register the model in the session with its
seed and scores. Results hold ids, numbers, and warnings, never the model's
text, because a distribution's text can contain category values.

``fit_model(dataset_id, schema_id, structure="composite", k=None, ...)``
   Fit a ``composite``, ``mixture`` (needs ``k``), or ``dpm`` (at most ``k``
   components) model to the dataset under the schema, with ``restarts``
   random starts (``best_of``). Other arguments: ``max_its``, ``delta``,
   ``init_p``, ``parent_id``, and ``notes``.

``auto_model(dataset_id, schema_id=None, max_components=20, ...)``
   Infer component estimators from the data (``get_estimator``) and fit a
   pruned Dirichlet-process mixture (``get_dpm_mixture``). Without
   ``schema_id`` a schema is inferred and stored.

``compare_models(model_ids, sort_by="auto")``
   A leaderboard of held-out log-likelihood per observation, BIC, AIC, ICL,
   and ``k`` from the stored scores. Nothing is refitted, so the result is
   deterministic. ``comparable`` is false, with a warning, if the models differ
   in dataset, schema, training size, or validation split.

Both fit tools hold out ``validation_fraction`` of the rows (default 0.2; 0
turns it off) with a shuffle that depends only on ``split_seed`` (default:
``seed``). Fits that share the data, the fraction, and ``split_seed`` are
scored on the same rows. ``seed`` is drawn and reported when omitted, so any
fit can be repeated by passing the reported seed back. BIC, AIC, and ICL use the
training rows; a DPM is scored on its effective components.

A category that appears only in the validation rows has zero probability, so
the held-out score is not finite. ``fit_model`` then stops with an error that
names the fields, and for a DPM it registers the model with no held-out score
and a warning. Fix it by ignoring or re-roling those fields (``update_schema``),
choosing another ``split_seed``, or setting ``validation_fraction`` to 0.

Exploration tools
-----------------

Three tools look inside a registered model. They reuse the model and never
refit it. Each returns tidy columnar data, a PNG image, and the path where the
PNG was saved under ``plots/`` in the session directory. Plots need matplotlib
(``pip install "dmx-learn[viz]"``, included in the ``agent`` extra); without it
the tool says which extra to install.

``embed(model_id, method="humap", representation=None, max_points=1000, seed=None)``
   Embed the rows of a ``mixture`` or ``dpm`` model in two dimensions with
   :func:`dmx.utils.humap.humap` (UMAP on Fisher or posterior features) or
   :func:`dmx.utils.htsne.htsne` (``max_its`` sets its updates). Without
   ``representation``, ``humap`` embeds Fisher-score features. If a component
   family has no Fisher score, the tool falls back to UMAP on the posterior
   and says so in ``fallback`` (``representation`` always names what was
   used). An explicit ``representation="fisher"`` that is not available is an
   error instead. ``htsne`` uses posterior features only. Returns
   ``points`` (columns ``row``, ``x``, ``y``, ``component``, where
   ``component`` is the row's most probable component) and colors the plot by
   component. A table larger than ``max_points`` is subsampled with ``seed``,
   which also sets UMAP's ``random_state``, so the same seed gives the same
   embedding.

``cluster_summary(model_id)``
   Per component: weight, soft count (sum of posteriors), hard count (rows
   whose most probable component it is), and mean confidence. For a ``dpm``
   model only components with weight at least ``0.5 / n`` are kept, as in
   ``get_dpm_mixture``; ``source_component`` is the index in the registered
   model and ``n_truncated`` its original number of components.

``search_depth(model_id, query_field, target_field, direction="both", n_queries=100, n_candidates=100, seed=None)``
   Paired retrieval, scored with :func:`dmx.utils.metrics.ranking_depth`. For
   each sampled query row the true value of ``target_field`` is ranked among
   the candidates' target values by the model's joint density of the row with
   the target replaced, which is proportional to the probability of the target
   given **all the other fields** of the row. ``query_field`` names the
   direction; it does not restrict what is conditioned on, so two different
   query fields give the same forward ranks (issue #336). Depth
   0 is a perfect first hit; ``normalized_depth`` is 0 for perfect and 0.5 for
   chance. With ``direction="both"`` each conditioning direction is measured
   and ``better_direction`` names the sharper one, because the two can differ
   a lot when one side is a long sequence.

Plots show component numbers, ranks, and weights. Field names in a plot go
through ``PrivacyFilter.label``, so at the ``aliased`` level they appear as
tokens.

Exporting a fit
---------------

``export_code(model_id, filename=None)``
   Write a standalone Python script that refits a model registered by
   ``fit_model`` or ``auto_model``. The script uses only public dmx APIs: it
   loads the data (``dmx.tabular.load_table``), applies the schema embedded in
   the script (``Schema.from_dict``), builds the estimator
   (``Schema.to_estimator``), and fits with the recorded seed, restarts,
   settings, and validation split (``best_of``, the Bayesian ``optimize``, or
   ``get_dpm_mixture``). Running it prints the training and held-out
   log-likelihoods as JSON, which equal the scores stored for the model
   (``expected`` in the tool result) when run on the same machine with the same
   package versions. The script is saved under ``exports/`` in the session
   directory (``filename`` must be a bare name ending in ``.py``) and is also
   returned as ``code``.

   The script loads the model's source file if it still exists, otherwise the
   session's stored copy of the table. It stops if the row count differs from
   the session's. It also exposes ``run()``, which returns the fitted model and
   the train and validation records, so it can be imported and extended.

   The file on disk always has the real column names. At the ``aliased`` level
   the ``code`` in the tool result shows tokens instead, and
   ``PrivacyFilter.resolve`` maps it back to the file's text. The script is
   formatted for black, isort, pylint, mypy, and pydocstyle with this
   repository's settings.

.. code-block:: console

   $ python .dmx/exports/fit_m_0003.py
   {"model_id": "m_0003", "seed": 1, "train_ll": -46437.59, "heldout_ll": -11711.63}

Skills
------

The repository ships skills that teach an agent to use these tools. The main
one is ``dmx-agent-workflow``: intake, profile, schema negotiation, a baseline
plus a primary model, diagnostics, explanation, and export. Its playbooks cover
choosing K and trusting clusters, field family selection, when to use keys, and
when to go Bayesian (DPM). It states the privacy rules and the known limits of
each step, so the agent tells the user when a result cannot be trusted.

The single source is ``skills/src/``. ``python harness/gen_skills.py`` writes
the copies that Claude Code reads (``.claude/skills/``) and Codex reads
(``.codex/skills/``), plus ``skills/dist/AGENTS.md``, an agent-agnostic file you
can copy into your own project. CI fails if a copy differs from the source, and
a test fails if a skill names a tool, tool argument, or ``dmx`` API that does
not exist. The repository's root ``AGENTS.md`` is a separate map for people who
change dmx-learn.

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
output filter, which is the privacy filter described below. A tool that returns
no such values must say so with ``returns_data=False``.

Privacy levels
--------------

The LLM never sees raw rows by default. The session's privacy level decides
what every tool result contains, and the filter, not a prompt, enforces it.
Change the level with ``--privacy`` or ``SessionStore.set_privacy``; it takes
effect on the next call.

``summaries`` (default)
   Column names and aggregates are shared. String values of a field are
   replaced with ``[redacted]`` if any stored schema marks the field
   ``sensitive`` or gives it the ``id`` role, or if the field has more than 20
   distinct values. Values of small categorical fields pass. Dict keys named
   ``rows``, ``sample_rows``, ``sample``, ``samples``, ``records``,
   ``raw_rows``, or ``head`` are removed, so tools must not use those keys for
   aggregates.

``aliased``
   As ``summaries``, and column names and the remaining category values become
   stable tokens such as ``col_3`` and ``cat_17``. The map is kept in
   ``aliases.json`` in the session directory, so tokens survive a restart and
   are never reused. Local code resolves them with
   ``PrivacyFilter.resolve`` (for exported reports and code); the LLM only ever
   sees tokens.

``full``
   Explicit opt-in. Results pass unchanged and sample rows are allowed.

Every filtered result carries a ``"privacy"`` entry with the level. Error
messages go through the same filter. Tools that draw images cannot be filtered
after the fact, so plot tools must label axes and legends with
``PrivacyFilter.label``.

.. code-block:: python

   from dmx.agent import PrivacyFilter, SessionStore, default_registry

   store = SessionStore(".dmx", privacy="aliased")
   registry = default_registry(
       observer=store.record_call, privacy=PrivacyFilter(store)
   )

Limits: numbers are never redacted by value, because an aggregate such as a
mean or a minimum cannot be told from a raw value, so aggregates of a
sensitive numeric field are shared. Only string values are matched. See the
tech-debt tracker for the open items.

API
---

.. automodule:: dmx.agent.registry
   :members:

.. automodule:: dmx.agent.store
   :members:

.. automodule:: dmx.agent.data_tools
   :members:

.. automodule:: dmx.agent.fit_tools
   :members:

.. automodule:: dmx.agent.explore_tools
   :members:

.. automodule:: dmx.agent.export_tools
   :members:

.. automodule:: dmx.agent.privacy
   :members:

.. automodule:: dmx.agent.privacy_filter
   :members:

.. automodule:: dmx.agent.aliases
   :members:

.. automodule:: dmx.agent.builtin
   :members:

.. automodule:: dmx.agent.server
   :members:

.. automodule:: dmx.agent.session
   :members:

.. automodule:: dmx.agent.cli
   :members:
