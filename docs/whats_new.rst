What's new in 1.2
==================

dmx-learn 1.2 turns the package into an expert agent for latent-variable
models on messy tables, and adds the model-selection and reproducibility
pieces that agent needs. Everything below is additive except the packaging
change in :ref:`whats-new-upgrade`. The full list is in the
`CHANGELOG <https://github.com/llnl/dmx-learn/blob/main/CHANGELOG.md>`_.

Highlights
----------

An expert agent for your table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Install ``dmx-learn[agent]`` and run ``dmx chat my_table.csv``. The agent
profiles the columns, proposes a typed schema with a reason for each field,
fits and compares models, explains the clusters, and exports a standalone
Python script that reproduces the fit.

* ``dmx-mcp``: an MCP server with thirteen deterministic tools. It works with
  any MCP client, including ones for on-premises and open-weight models. The
  model chooses structure and explains; the tools compute every number.
* ``dmx chat``: a launcher for Claude Code, Codex, or ``mcphost`` with the
  server attached.
* ``dmx.agent.Session``: the same tools as Python methods, for notebooks.
* Privacy is enforced in the tool layer (``summaries``, ``aliased``, ``full``),
  and sensitive or ID fields are redacted.

See :doc:`agent` and :doc:`cli`.

Typed tables without one-hot encoding
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``dmx.tabular`` reads a CSV or DataFrame, infers a ``Schema`` of roles and
families (with a reason for every field), round-trips it as JSON, and builds
the matching estimator with ``Schema.to_estimator``.

Model selection you can script
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``num_params()`` on every ``dmx.stats`` and ``dmx.bstats`` distribution.
* ``dmx.utils.scores``: held-out and k-fold log-likelihood, BIC, AIC, and ICL.
* ``verbose=False`` and ``progress_callback`` on the fitting and embedding
  helpers, so library calls can run quietly.

Fisher-geometry ``humap``
~~~~~~~~~~~~~~~~~~~~~~~~~

``humap(..., representation="fisher")`` places records by where they sit inside
a cluster, not only by which cluster they belong to. Fisher scores exist for the
``dmx.stats`` leaves, combinators, sequences, HMMs, and nested mixtures, with
MPI and Spark versions. The default representation is unchanged. See
:doc:`utils/fisher_embedding`.

Reproducibility
~~~~~~~~~~~~~~~

Every stochastic entry point takes a ``seed`` and reports the one it used.
``optimize`` and ``iterate`` no longer share one import-time random state
across calls. See :doc:`seeds`.

.. _whats-new-upgrade:

Upgrade notes
-------------

* **pyspark is no longer a core dependency.** If you use Spark RDDs, install
  ``dmx-learn[spark]`` (or ``dmx-learn[distributed]`` for Spark and MPI).
  Importing a Spark module without pyspark raises an ``ImportError`` with this
  hint.
* New extras: ``agent`` (agent server, plotting, and UMAP) and ``viz``
  (matplotlib). The core install has no matplotlib or mcp dependency.
* Calls that pass ``rng`` or ``seed`` behave as before. Unseeded calls now draw
  a fresh seed per call and report it.

Known limits
------------

* ``fit_model`` stops on the default validation split when a category appears
  only in the held-out rows, which high-cardinality categorical fields often
  cause. Ignore or re-role the field, pick another ``split_seed``, or set
  ``validation_fraction=0``. See :ref:`agent-limits`.
* ``dmx chat`` run from a PyPI install, outside a checkout, does not include
  the ``dmx-agent-workflow`` skill. Copy ``skills/dist/AGENTS.md`` from the
  repository into your project.
* The default ``humap`` posterior path can fail with NaN on some inputs
  (#312).
* No open-weight model has been evaluated with the agent yet.

What's next
-----------

Later 1.x releases plan search and diagnostics (1.3), queries and exploration
(1.4), and distributed scale-out from the agent (1.5). Version 2.0 is where
breaking changes will land. The roadmap is in
``harness/exec-plans/active/expert-agent.md``.
