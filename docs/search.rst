.. _search:

Structure search
================

``dmx.search`` is the layer above :mod:`dmx.tabular` that describes and builds
model structures. It currently holds the **structure grammar** and its builder,
**per-field diagnostics**, and the **residual dependence matrix**; the search
driver builds on them (Epic 5, #229).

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
