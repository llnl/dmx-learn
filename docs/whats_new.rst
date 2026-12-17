What's new
==========

This page covers the two latest releases, newest first. Everything is
additive: existing signatures and defaults are unchanged (the one packaging
change is in :ref:`whats-new-upgrade`). The full list is in the
`CHANGELOG <https://github.com/llnl/dmx-learn/blob/main/CHANGELOG.md>`_.

.. contents::
   :local:
   :depth: 1

What's new in 1.2.1
-------------------

dmx-learn 1.2.1 adds model selection that looks at a fitted model and acts on
what is wrong with it. Diagnostics say which field has the wrong family, which
pairs of fields the model treats as independent although they are not, and
which mixture components are empty or duplicated. A deterministic beam search
turns those flags into moves over classes that already exist in ``dmx.stats``
and returns a report you can read. The agent runs all of it.

Highlights in 1.2.1
~~~~~~~~~~~~~~~~~~~

Structure search
^^^^^^^^^^^^^^^^

``dmx.search.structure_search(table, schema, seed=...)`` starts from the
independence model and mixtures, applies moves (swap a field's family, change
``K``, drop an irrelevant field, split a block of dependent fields, share
components across groups), and keeps the best candidates by k-fold held-out
log-likelihood, or by BIC, AIC, or ICL. Among candidates within one standard
error of the best, the one with the fewest parameters wins. Code runs the search
and the caller steers it with ``SearchSteering`` (forbid moves, fix families,
set the range of ``K`` and the budgets); no language model is needed for a
correct result. The same seed gives the same path. Above 100,000 rows it
searches a subsample and refits the best candidates on all rows.

Structures are frozen, JSON-serializable nodes (``Composite``, ``Mixture``,
``Blocks``, ``Keyed``, ``TreeOverFields``, ``GaussianBlock``, and others) that
build ordinary ``dmx.stats`` estimators. Nothing is one-hot encoded. See
:doc:`search`.

Diagnostics you can call on their own
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``diagnose_fields``: each field's held-out fit inside the model, and ranked
  family-swap suggestions (for example ``Gaussian`` to ``LogGaussian``).
* ``residual_dependence``: pairwise mutual information in the data against what
  the fitted model implies, with a bootstrap noise floor and a heatmap under
  ``[viz]``.
* ``diagnose_components``: near-empty and near-duplicate components, ambiguous
  posteriors, irrelevant fields, and group-weight divergence.

A readable search report
^^^^^^^^^^^^^^^^^^^^^^^^

``SearchReport.from_result(result)`` renders a search as a leaderboard with
confidence intervals, a lineage tree (every candidate with its move, the
diagnostic that proposed it, and its score change), the reason for the
selection, and warnings. A report that mixes models of different fields says so
in its own text. It holds field names and numbers, never data values.

Search in the agent
^^^^^^^^^^^^^^^^^^^

``dmx-mcp`` now has seventeen tools. ``run_structure_search`` runs the search
and registers the report, the winning schema, and the winning model.
``diagnose_model``, ``propose_moves``, and ``residual_dependence`` read a
registered model and return the evidence behind each suggestion. ``export_code``
writes a script that refits the winner with the recorded seeds. Three new
playbooks cover missing dependence, reading a search report, and steering the
search. See :doc:`agent`.

How it compares
^^^^^^^^^^^^^^^

The synthetic benchmark suite plants K, field families, dependence, group
weights, anomalies, and an irrelevant field, and scores recovery as well as
held-out log-likelihood. Against one-hot sklearn Gaussian mixtures and StepMix,
over 6 cases and 5 seeds, ``structure_search`` has the best held-out
log-likelihood in 20 of 30 runs and wins 4 of 6 cases. It beats
``get_dpm_mixture`` in 25 of 30 runs, both sklearn baselines in 30 of 30, and
StepMix in 22 of 30. It does not win ``dependent_fields`` (StepMix's
full-covariance Gaussian fits that pair as well) or ``anomalies`` (a tie within
0.01 nats). These are in-house cases, so read them as evidence that the moves
work, not as a general ranking. The tables are in
``_benchmarks/synthetic_suite/baselines.md``, and
``python -m tests.agent_bench.report`` regenerates them (the baseline packages
are in ``_benchmarks/requirements-baselines.txt``, not in an extra).

Upgrade notes for 1.2.1
~~~~~~~~~~~~~~~~~~~~~~~

* No change is needed to upgrade from 1.2.0. ``dmx.search`` is new; nothing
  existing was changed.
* A column name shorter than three characters (``x``, ``id``) is now also hidden
  inside longer strings at the ``aliased`` privacy level. A column named ``id``
  also hides the word "id" in tool text.
* ``fit_config`` of a registered model gains ``stage``, and ``expected`` in an
  ``export_code`` result gains ``search_score`` for a searched model only.

Known limits in 1.2.1
~~~~~~~~~~~~~~~~~~~~~

* The diagnostics support ``Composite`` and ``Mixture(Composite)``. A winner with
  blocks, keys, or a tree is scored and exported, but the agent cannot
  re-diagnose it (#359, #362, #365).
* Residual dependence on set, sequence, and text fields sees only their size, not
  which items occur (#363).
* ``export_code`` refuses a winner that was refit after a search on a subsample
  (more than 100,000 rows), because its warm start cannot be recreated (#376).
* The search tools have not been run with a live model; only unit tests and
  stand-in clients cover them.
* The 1.2.0 limits below still apply.

What's new in 1.2
-----------------

dmx-learn 1.2 turns the package into an expert agent for latent-variable
models on messy tables, and adds the model-selection and reproducibility
pieces that agent needs. Everything below is additive except the packaging
change in :ref:`whats-new-upgrade`. The full list is in the
`CHANGELOG <https://github.com/llnl/dmx-learn/blob/main/CHANGELOG.md>`_.

Highlights in 1.2
~~~~~~~~~~~~~~~~~

An expert agent for your table
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``dmx.tabular`` reads a CSV or DataFrame, infers a ``Schema`` of roles and
families (with a reason for every field), round-trips it as JSON, and builds
the matching estimator with ``Schema.to_estimator``.

Model selection you can script
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``num_params()`` on every ``dmx.stats`` and ``dmx.bstats`` distribution.
* ``dmx.utils.scores``: held-out and k-fold log-likelihood, BIC, AIC, and ICL.
* ``verbose=False`` and ``progress_callback`` on the fitting and embedding
  helpers, so library calls can run quietly.

Fisher-geometry ``humap``
^^^^^^^^^^^^^^^^^^^^^^^^^

``humap(..., representation="fisher")`` places records by where they sit inside
a cluster, not only by which cluster they belong to. Fisher scores exist for the
``dmx.stats`` leaves, combinators, sequences, HMMs, and nested mixtures, with
MPI and Spark versions. The default representation is unchanged. See
:doc:`utils/fisher_embedding`.

Reproducibility
^^^^^^^^^^^^^^^

Every stochastic entry point takes a ``seed`` and reports the one it used.
``optimize`` and ``iterate`` no longer share one import-time random state
across calls. See :doc:`seeds`.

.. _whats-new-upgrade:

Upgrade notes for 1.2
~~~~~~~~~~~~~~~~~~~~~

* **pyspark is no longer a core dependency.** If you use Spark RDDs, install
  ``dmx-learn[spark]`` (or ``dmx-learn[distributed]`` for Spark and MPI).
  Importing a Spark module without pyspark raises an ``ImportError`` with this
  hint.
* New extras: ``agent`` (agent server, plotting, and UMAP) and ``viz``
  (matplotlib). The core install has no matplotlib or mcp dependency.
* Calls that pass ``rng`` or ``seed`` behave as before. Unseeded calls now draw
  a fresh seed per call and report it.

Known limits in 1.2
~~~~~~~~~~~~~~~~~~~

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

1.2.2 extends the diagnostics to every structure the search builds and adds
benchmarks on set and sequence fields and on public data. 1.2.3 adds queries
and exploration, and 1.2.4 adds distributed scale-out from the agent. 1.3.0
gathers these with a user guide and a technical report, and lists what 2.0
will remove. Breaking changes wait for 2.0. The roadmap is in
``harness/exec-plans/active/expert-agent.md``.
