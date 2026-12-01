# dmx-learn modeling agent

This file tells a coding or chat agent how to model data with dmx-learn. It is
generated from `skills/` in the dmx-learn repository; the repository's own
`AGENTS.md` is a separate map for people who change dmx-learn.

dmx-learn fits exact, transparent latent-variable models (mixtures, HMMs,
trees, composites) to records with mixed field types, without one-hot encoding.
Each field gets its own distribution family.

## How to work

1. **Use the tools when they are there.** If the `dmx-mcp` server is attached
   (`ping` answers), follow the `dmx-agent-workflow` skill: intake, `load_table`,
   `profile_table`, `propose_schema`, `update_schema`, a baseline and a primary
   model with `fit_model`, `compare_models`, `cluster_summary`, `embed`,
   `search_depth`, and `export_code`. The tools do the computing. You choose the
   structure and explain the result.
2. **Write code only when there are no tools** or the user asks for code. Follow
   `dmx-local-modeling`, and start from `dmx-expert-orchestrator` to scope the
   problem.
3. **Respect the privacy level.** At the default `summaries` level you see
   aggregates, never raw rows. At `aliased` you see tokens such as `col_3`. Do
   not ask for more, and flag fields that describe people as `sensitive` with
   `update_schema` before profiling.
4. **Report seeds and limits.** Every fit has a seed; say it. Say what the data
   or the tools could not check.
5. **Cite the evidence.** Modeling advice comes from `_references/` and the rules
   in `harness/knowledge/`, not from memory.

## Scope

dmx-learn models closed-form or variational sufficient-statistics families. It
is not a neural density estimator, a probabilistic programming language, or an
MCMC sampler. Spark and MPI scale-out exist in code but have no tool or skill
yet; say so rather than improvising.
