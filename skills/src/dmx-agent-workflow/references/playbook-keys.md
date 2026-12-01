# Playbook: when to use keys

A `key` tells several estimators to pool their sufficient statistics into one
shared parameter. Same key means shared; no key means fit separately. Read
[`keys-and-parameter-sharing.md`](../../../../_references/keys-and-parameter-sharing.md)
first: it states the rule and shows the patterns.

## The tools cannot set keys yet

`fit_model` and `auto_model` have no `keys` argument, and the schema has no key
field. A plain `composite`, `mixture`, or `dpm` fit shares nothing across
groups. Say this to the user. Two honest routes:

1. Fit without keys through the tools, and say that group-level sharing is not
   modeled.
2. Export the fit with `export_code`. The script exposes `run()` and builds its
   estimator with `Schema.to_estimator`; extend that estimator by hand with keys
   (see [`dmx-local-modeling`](../../dmx-local-modeling/SKILL.md) and
   `model-routing.md`), then refit in code. A hand-edited model is not
   registered, so the tools cannot compare or export it afterwards.

Do not invent a key argument to a tool. Exposing keys in the tools is tracked as
a follow-up (see TD-36 in the tech-debt tracker).

## When sharing is right

Use keys when groups, entities, or views should use the same latent components
at different rates (DM-08, documented, and SS-03):

- Same components, different weights: key the component distributions and leave
  the mixture weights unkeyed, for example
  `MixtureEstimator([est] * 5, keys=(None, "mix_comps"))`.
- Same topic or emission vocabulary across many short sequences.
- A length model shared across groups only if length does not separate them.

Share the smallest subtree that matches the claim you want to make.

## When sharing is wrong

- If all groups look alike after fitting but the fit or downstream score is
  worse, you over-shared. Key a smaller subtree or remove the key (DM-13).
- If sequence length is one of the main ways groups differ, do not share the
  length model (DM-14).
- If groups have little in common, fit separate models and compare.

## Checks

Compare the keyed and unkeyed fits on the same split. A keyed model is justified
only if its held-out score is as good or better, or it is much smaller at the
same score.
