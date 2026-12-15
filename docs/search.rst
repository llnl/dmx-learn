.. _search:

Structure search
================

``dmx.search`` is the layer above :mod:`dmx.tabular` that describes and builds
model structures. It currently holds the **structure grammar** and its builder,
and **per-field diagnostics**; the search driver builds on them (Epic 5, #229).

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
