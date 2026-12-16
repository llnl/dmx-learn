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

=====================  ====================================================
Node                   What it builds
=====================  ====================================================
``Composite``          independent per-field estimators
``Mixture``            ``k`` components, each a copy of its child
``Blocks``             independent children (a composite of mixtures)
``Coupled``            ``JointMixtureEstimator`` over two blocks
``Hierarchical``       ``HierarchicalMixtureEstimator`` over one collection
                       field (set, sequence, text)
``Keyed``              per-group weights over shared components
``TreeOverFields``     ``ICLTreeEstimator`` over integer-coded fields
``Sequence``           hidden Markov model or Markov chain for one field
=====================  ====================================================

An unsupported node and field combination raises
:class:`~dmx.search.StructureError` that names the node and the field. There is
no silent fallback. ``Hierarchical`` needs a collection field, ``TreeOverFields``
needs ``IntegerCategorical`` fields with ``min_val=0`` and ``max_val`` set, and
``Keyed`` stores its group labels in the node so it builds without data.

Seeds: building an estimator and regrouping records are deterministic and take
no seed. Seeds belong to the fit (see :ref:`seeds`).

Per-field diagnostics
---------------------

:func:`~dmx.search.diagnose_fields` asks, for each field of a ``Composite`` or
``Mixture(Composite)`` structure, whether another family would model that field
better. All scores are held-out (k-fold) and every fit uses the same folds.

.. code-block:: python

   from dmx.search import Composite, Mixture, diagnose_fields

   diag = diagnose_fields(table, schema, Mixture(Composite(), 2), seed=1)
   for d in diag.suggestions:               # largest gain first
       print(d.field, d.current_family, "->", d.best_family, d.gain, d.z)
   frame = diag.to_frame()                  # one row per field and family

Each field reports ``model_ll`` (its marginal held-out log-likelihood inside the
fitted structure, as evidence) and a single-field fit of every candidate family.
A candidate is compared with the single-field fit of the *current* family, not
with ``model_ll``: a mixture marginal is more flexible than one family, so using
it as the baseline would hide a wrong family. A swap is suggested when the best
candidate gains at least ``MIN_GAIN`` (0.05 nats per observation) and the paired
per-fold gain has a t statistic of at least ``MIN_Z`` (3.0). Both are arguments.

A ``continuous`` field also tries the ``positive_continuous`` families (and the
reverse), because a Gaussian on skewed positive data is the typical wrong family
and ``LogGaussian`` lives under ``positive_continuous``. The suggestion names the
role (``best_role``). A family the data cannot support is reported as unusable
with a reason, not dropped. Other nodes raise
:class:`~dmx.search.StructureError`.

Seeds: ``seed`` fixes the folds and every fit and is stored on the result
(``diag.seed``); ``None`` draws one (see :ref:`seeds`). Results are numbers only;
the agent explains them.

Residual dependence
-------------------

:func:`~dmx.search.residual_dependence` asks where a fitted ``Composite`` or
``Mixture(Composite)`` leaves dependence between fields unexplained. For every pair
of fields it compares the mutual information (MI, nats) in the data with the MI
the fitted model implies.

.. code-block:: python

   from dmx.search import Composite, Mixture, residual_dependence

   dep = residual_dependence(table, schema, Composite(), seed=1)
   for p in dep.flagged:                    # largest gap first
       print(p.field_a, p.field_b, p.gap, p.floor)
   frame = dep.to_frame()                   # one row per pair
   fig = dep.plot()                         # heatmap, needs dmx-learn[viz]

   # after a model that captures the dependence, the gap falls inside the floor
   dep = residual_dependence(table, schema, Mixture(Composite(), 3), seed=1)

The result has an empirical, a model-implied, and a floor matrix, and
``gap = empirical - model_mi``. A fitted ``model`` can be passed in; otherwise the
structure is fitted to all rows. MI is a diagnostic of the fitted structure, so it
is computed on the rows the model was fitted to.

**Discretizer.** MI is estimated on discrete codes, from the record values the
model consumes and samples. The mapping is fitted on the data and then applied to
the model samples, so both sides use the same cells.

=========================================  ===================================
Field                                      Reduced to
=========================================  ===================================
continuous, positive, count, datetime      its values if there are at most
                                           ``max_bins`` (5) distinct ones, else
                                           equal-frequency bins
categorical, binary, label, id             the ``max_symbols`` - 1 (7) most
                                           frequent labels and ``other``
set, sequence, text                        its size, then binned as a number
missing (``None``)                         its own symbol
=========================================  ===================================

Sizes mean that dependence in *which* items occur is not seen (TD-50, #363).

**Noise floor.** ``reps`` (20) samples of ``len(table)`` rows are drawn from the
fitted model, and each gives an MI matrix (a parametric bootstrap). ``model_mi``
is their mean and ``floor`` is ``noise_z`` (3) times their standard deviation: how
far the empirical MI of a pair moves when the model is right. A pair is flagged
when its gap exceeds the floor and ``min_gap`` (0.01 nats). Because both MI
numbers use the same ``n`` and the same bins, the positive bias of the plug-in
estimate cancels in the gap.

Seeds: ``seed`` fixes the fit and every model sample and is stored on the result
(``dep.seed``); ``None`` draws one (see :ref:`seeds`). Other nodes raise
:class:`~dmx.search.StructureError` (#362). The result holds numbers only; the
agent explains them. A flagged pair is evidence for a tree edge or a shared block
(knowledge rules DM-02 and DM-03, still ``proposed``: the search, #234, tests
whether the move helps).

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
