.. _search:

Structure search
================

``dmx.search`` is the layer above :mod:`dmx.tabular` that describes and builds
model structures. It currently holds the **structure grammar** and its builder;
diagnostics and the search driver build on them (Epic 5, #229).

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

API
---

.. automodule:: dmx.search.structure
   :members:
   :member-order: bysource

.. automodule:: dmx.search.build
   :members:
