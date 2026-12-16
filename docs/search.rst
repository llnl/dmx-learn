.. _search:

Structure search
================

``dmx.search`` is the layer above :mod:`dmx.tabular` that describes and builds
model structures. It holds the **structure grammar** and its builder,
**per-field diagnostics**, the **residual dependence matrix**, **component
health**, and the **beam search** that turns their flags into moves (Epic 5,
#229).

A *structure node* says how the modeled fields of a schema are arranged into one
model. Nodes are frozen dataclasses that compare by value and round-trip through
versioned JSON. Every node maps to classes that already exist in ``dmx.stats``
(decision D4); nothing is one-hot encoded.

.. code-block:: python

   from dmx.search import (
       Blocks, Composite, Mixture, build_estimator, node_records,
   )
   from dmx.utils.estimation import optimize

   node = Blocks((
       Mixture(Composite(("x", "y")), 2),   # first latent variable
       Mixture(Composite(("c", "n")), 3),   # second latent variable
   ))
   est = build_estimator(schema, node)
   data = node_records(table, schema, node)  # one entry per block
   model = optimize(data, est, max_its=20, seed=1)

Nodes
-----

.. list-table::
   :header-rows: 1
   :widths: 22 44 34

   * - Diagnostic
     - Number
     - Flagged when
   * - near-empty component
     - mixture weight
     - below ``MIN_WEIGHT`` (0.05)
   * - near-duplicate pair
     - symmetric KL between the components, nats
     - below ``DUP_KL`` (2.0)
   * - posterior entropy
     - share of rows whose largest posterior is below ``AMBIGUOUS_P`` (0.8)
     - above ``AMBIGUOUS_FRAC`` (0.15)
   * - group-weight divergence
     - ``KL(group mean posterior || pooled weights)``
     - above the permutation floor and ``MIN_GROUP_DIV`` (0.01)
   * - irrelevant field
     - mutual information of component and field, nats
     - below ``IRRELEVANT_MI`` (0.05)

**KL without closed forms.** A component of a ``Composite`` factorizes over fields,
so the KL between two components is a sum of per-field KLs. Each is a Monte Carlo
estimate from ``n_samples`` (2000) draws of the field's distribution, using only a
sampler and ``seq_log_density``, which every family has. The same draws give the
component-field mutual information, so no family needs a special case.

**Group-weight divergence.** ``group_field`` is a table column (usually a
``group_key`` field, which is not modeled). Each group's mean posterior is its soft
set of component weights. The floor is the mean plus ``noise_z`` (3) standard
deviations of the same divergence under ``reps`` (200) permutations of the labels,
which absorbs the upward bias of small groups.

The diagnostics are in-sample, since they describe the fitted structure. A fitted
``model`` can be passed in. ``seed`` fixes the fit, the draws and the permutations
and is stored on the result (``health.seed``); ``None`` draws one (see
:ref:`seeds`). The result holds numbers only; the agent explains them.

Beam search
-----------

``structure_search(table, schema, seed=...)`` looks for a structure that fits a
table. Code drives it and the caller steers it (decision D2): no language model
is needed for a correct result.

.. code-block:: python

   from dmx.search import SearchSteering, structure_search

   result = structure_search(
       table, schema, seed=7,
       steering=SearchSteering(k_range=(2, 6), forbid=("keyed_sharing",),
                               max_fits=30),
   )
   result.best.node            # the selected structure node
   result.lineage()            # root -> selected, each with the move that made it
   result.leaderboard()        # scored candidates, best first, with fold SEs

The search starts from the independence model and mixtures at ``K = 2, 4, 8``
(inside ``k_range``). It runs the diagnostics on the best ``beam_width``
candidates, turns their flags into moves, fits and scores the results, and keeps
the best ``beam_width``. It stops when nothing new is proposed (``converged``) or
at ``max_depth``, ``max_fits`` or ``time_budget``; ``result.stopped_by`` says which.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Diagnostic
     - Move
   * - per-field swap suggestion
     - ``swap_family``: change that field's family (and role)
   * - near-empty or duplicate components
     - ``change_k``: fewer components
   * - high posterior entropy
     - ``change_k``: one more component
   * - none (K neighbors)
     - ``change_k``: ``K - 1`` and ``K + 1``, judged by score alone, because the
       ladder at the roots is coarse
   * - irrelevant field
     - ``drop_field``: move it out of the mixture (``Blocks``)
   * - residual dependence between fields
     - ``split_blocks``: the fields get their own block (a mixture of
       independent fields, and when every field is ``Gaussian`` also a
       ``GaussianBlock``, one full-covariance Gaussian with the rest either
       independent or in the mixture); ``tree_edge`` instead when they are
       integer-coded (``IntegerCategorical``, values ``0..S-1``)
   * - group-weight divergence
     - ``keyed_sharing``: group weights over shared components (needs a
       ``group_key`` field)

Each candidate records the move and the diagnostic numbers that proposed it
(``candidate.move.trigger``). A move the builder rejects is dropped and listed in
``result.skipped`` with the reason.

**Scoring.** The default objective is k-fold held-out log-likelihood per row
(``k_folds=3``), with every candidate scored on the same folds. The selected
candidate follows the one-standard-error rule: among candidates within one
standard error of the best score, the one with the fewest parameters wins.
``"bic"``, ``"aic"`` and ``"icl"`` are options (ICL needs a single latent class,
so it leaves a ``Composite`` or ``Blocks`` candidate ``unscorable``, with the
reason on the candidate).

**Steering** is a ``SearchSteering``: ``forbid`` (move kinds), ``fixed_families``
(a field's family is set at every root and never swapped), ``start_nodes`` (extra
roots, which is how a structure is pinned), ``k_range``, ``objective``,
``beam_width``, ``max_depth``, ``max_fits``, ``time_budget``.

**Seeds.** ``seed`` is reported on the result (and as a ``"start"`` progress
event); ``None`` draws one. Every fit and diagnostic takes a seed derived from the
search seed and the candidate's structure, so a candidate's result does not depend
on when the search reached it and the same seed gives the same path. ``max_fits``
is a deterministic stop. ``time_budget`` is wall-clock, so where it cuts a run can
differ between runs.

**Scale.** Above ``SCALE_ROWS`` (100,000) rows the search runs on a seeded
subsample of ``SUBSAMPLE_ROWS`` (20,000) rows and refits the best ``REFIT_TOP``
(3) candidates on all rows, starting from the subsample fit. ``result.subsampled``
says so, and the leaderboard then lists the refits.

**Limits.** Only ``Composite`` and ``Mixture(Composite)`` candidates have
diagnostics (#359, #362, #365), so a candidate with ``Blocks``, ``Keyed`` or a
tree is scored but not expanded further. Warm starts are used only for the refit
on all rows (the structure changes with every other move, so there is no model to
start from). ``result.fits`` counts candidates; the diagnostics' own fits are not
counted, so use ``time_budget`` to bound total time. Pinned moves are expressed as
``start_nodes`` and ``fixed_families``. On the synthetic suite
(``_benchmarks/synthetic_suite.md``) the search recovers the planted K, a wrong
family, an irrelevant field and group weights; a coupled pair of Gaussian fields is
found as a block but fitted with a many-component mixture, because no family in the
grammar models a full-covariance Gaussian.

Reading a SearchReport
----------------------

``SearchReport.from_result(result)`` (#235) turns a ``SearchResult`` into
something to read. It builds no models and uses no random numbers; it reports the
seed of the search.

.. code-block:: python

   from dmx.search import SearchReport, structure_search

   result = structure_search(table, schema, seed=1)
   report = SearchReport.from_result(result)       # ci_level=0.95
   print(report.to_markdown())                      # text for a reader
   report.to_json()                                 # versioned JSON, no NaN
   report.to_frame()                                # the leaderboard
   store.add_report(report)                         # agent session registry

**Leaderboard.** The final candidates (the refits on all rows after a
subsample), best score first. ``score`` is the objective per row, higher is
better. ``se`` is the standard error of the per-row fold scores. The interval is
``score +/- t * se`` with the Student t value for ``folds - 1`` degrees of
freedom (4.30 for three folds), so it is wide on purpose. It is ``n/a`` with
fewer than two folds and for BIC, AIC and ICL, which have no folds.
``within_1se`` marks candidates within one standard error of the top score:
those are the ones the one-standard-error rule chooses among, taking the fewest
parameters.

**Comparable.** ``report.comparable`` is false, and the Markdown starts its
warnings with "Not comparable", when the leaderboard candidates model different
sets of fields or were scored on different row counts. Other warnings say that
the search stopped on a budget, that it ran on a subsample, and which
candidates could not be scored and why. Read the warnings before the ranking.

**Lineage.** Every candidate appears once, under its parent, with the move, the
one-line description, the diagnostic that proposed it (``component_health``,
``field_diagnostics``, ``residual_dependence`` or ``k_neighbor``) with its
numbers, and the score change against its parent. The chain to the selected
candidate is marked, and moves the diagnostics proposed but the builder
rejected are listed under their parent.

**Rationale.** ``report.rationale`` states, from fixed templates, which
candidate was selected, whether the one-standard-error rule chose a smaller
model than the top score, and the steps of the selected path. It does not
interpret the numbers; an agent does that.

**Agent tools.** ``run_structure_search``, ``diagnose_model``, ``propose_moves``
and ``residual_dependence`` call this package from the agent (see
:ref:`search-tools`). ``run_structure_search`` registers the report, the winning
schema and the winning model in the session.

**Privacy.** A report holds field names, family names, structure labels and
numbers. A ``Keyed`` node's group labels are data values, so a label shows only
their count. Output returned by an agent tool still goes through the privacy
filter (D8). The report registered with ``SessionStore.add_report`` is stored in
the local session directory like any other entry.

API
---

.. automodule:: dmx.search.structure
   :members:
   :member-order: bysource

.. automodule:: dmx.search.build
   :members:

.. automodule:: dmx.search.field_diagnostics
   :members:
   :member-order: bysource

.. automodule:: dmx.search.residual_dependence
   :members:
   :member-order: bysource

.. automodule:: dmx.search.component_health
   :members:
   :member-order: bysource

.. automodule:: dmx.search.fit
   :members:
   :member-order: bysource

.. automodule:: dmx.search.moves
   :members:
   :member-order: bysource

.. automodule:: dmx.search.beam
   :members:
   :member-order: bysource

.. automodule:: dmx.search.report
   :members:
   :member-order: bysource
