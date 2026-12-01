---
status: active
kind: principles
epic: untracked
updated: 2026-12-01
---

# Golden principles

Rules that keep the codebase consistent for people and agents. Each one has a
number (`GP-NN`), a reason, a **check**, and the **fix message** a failing check
should print. The short list agents read first is in
[`AGENTS.md`](../AGENTS.md); this file is the source.

A check is **enforced** when CI fails on a violation, **partial** when some of
it is tested, and **planned** when only review catches it today. Principles are
only as strong as their checks, so a planned check is debt: the harness plan
(H5–H8) names where each one lands.

| ID | Principle | Check today |
|---|---|---|
| GP-01 | New models run through `seq_update` | Partial |
| GP-02 | No one-hot encoding inside dmx | Review |
| GP-03 | 1.x is additive | Review (planned: signature snapshot) |
| GP-04 | Seeds in, seeds reported | Partial |
| GP-05 | No `print` in library code | Not met (TD-16); planned test |
| GP-06 | Imports point down the layers | Enforced |
| GP-07 | Optional dependencies stay optional | Partial |
| GP-08 | Deterministic tools, the LLM steers | Partial |
| GP-09 | Privacy is enforced in the tool layer | Enforced for `returns_data` tools (#221); images and low-cardinality sensitive fields before a schema exists are open (TD-30) |
| GP-10 | Knowledge lives in the repo, owned by an issue | Enforced; issue state checked weekly |
| GP-11 | New modules stay small | Planned |

---

## GP-01: New models run through `seq_update`

**Rule.** A new distribution is a closed-form or variational
sufficient-statistics model: it has an estimator, an accumulator that combines
across shards, an encoder, and a sampler. No neural densities, PPL syntax,
MCMC, or copulas ([`docs/scope.rst`](../docs/scope.rst)).

**Why.** The accumulator protocol is what lets one model run locally, under
MPI, and on Spark with no extra code, and what lets every fit be reproduced.

**Check.** Partial. `tests/harness/` fails when any family lacks a sampler, an
estimator, `num_params`, or a complete accumulator (the capability matrix
records each piece; known `bstats` gaps are listed in TD-22 and may not
grow). The shared harness in `tests/stats/` exercises each family's protocol.
Review still judges whether the model is closed-form or variational.

**Fix message.** "This family has no accumulator `combine`/`seq_update`.
Implement them (see `ARCHITECTURE.md`, 'Layer 0 in detail') or move the idea
out of dmx per `docs/scope.rst`."

## GP-02: No one-hot encoding inside dmx

**Rule.** Categorical, count, set, and sequence fields use their own families.
dmx never expands a field into indicator columns. One-hot appears only in
benchmark baselines for comparison (#238).

**Why.** It's the product claim: heterogeneous records modeled as they are.

**Check.** Review.

**Fix message.** "Use the family for this field's role (categorical,
integer multinomial, sequence, set) instead of expanding it."

## GP-03: 1.x is additive

**Rule.** Don't change existing public signatures or defaults in 1.x.
Breaking changes wait for 2.0 (#256). New options get defaults that preserve
current behavior (decision D3, F11).

**Why.** Agents and users script against these signatures.

**Check.** Review. Planned: a signature snapshot test against the last tag.

**Fix message.** "This changes a public signature or default. Add a keyword
argument with the old behavior as its default, or defer to #256."

## GP-04: Seeds in, seeds reported

**Rule.** Every stochastic entry point accepts a seed and reports the seed it
used. Use `dmx.utils.seeding`, never the legacy global `np.random.*` functions
([`docs/seeds.rst`](../docs/seeds.rst), #210).

**Why.** `export_code` has to reproduce a fit exactly.

**Check.** Partial. `tests/utils/test_seeding.py` covers the helpers, and
`src/dmx` has no legacy `np.random.seed/rand/randn/...` calls as of
2026-11-30. Planned: a lint that rejects them.

**Fix message.** "Take a `seed` or `rng` argument, derive generators with
`dmx.utils.seeding`, and report the seed."

## GP-05: No `print` in library code

**Rule.** Library code reports progress through `verbose=` and
`progress_callback` with `dmx.utils.progress` events, and logs through
`logging` at DEBUG. Examples and tests may print (#209).

**Why.** Agent tools need quiet, structured output.

**Check.** **Not met today:** five `print` lines in `stats/lda.py` and
`utils/pvalues.py` (TD-16). Planned: a test that greps `src/dmx` for `print(`,
added in the PR that fixes TD-16.

**Fix message.** "Remove the print. Use `progress_callback` for progress or
`logging.getLogger(__name__).debug` for diagnostics."

## GP-06: Imports point down the layers

**Rule.** A layer imports only from its own layer or one below it
([`ARCHITECTURE.md`](../ARCHITECTURE.md)). A `dmx.utils` module imported by
`stats` or `bstats` must not import `dmx.stats` or `dmx.bstats`, even inside a
function. The model backends don't import each other.

**Why.** Prevents cycles, and keeps every layer usable without the agent.

**Check.** Enforced in CI (`harness.yml`): `harness/check_imports.py` reads the
source with `ast` and counts every import, including deferred and
`TYPE_CHECKING` ones. A module no layer claims also fails, so new modules must
pick a layer. The one cross-backend import is listed in `EXCEPTIONS` (TD-24),
and a stale exception fails too.

**Fix message.** "Imports point down the layers. Move the shared code into a
primitive module, or pass it in as an argument."

## GP-07: Optional dependencies stay optional

**Rule.** `import dmx` and `import dmx.stats` never import `torch`, `mpi4py`,
`umap`, `pyspark`, `matplotlib`, or `mcp` at module level. Use the guards in
`dmx.utils.optional` and `dmx.utils.spark`, which name the extra to install.

**Why.** Core installs stay light, and a missing extra gives a clear error.

**Check.** Partial. `tests/utils/test_optional.py` tests the guards. Planned:
a test that imports the core packages with the extras blocked.

**Fix message.** "Import this inside the function that needs it, through
`dmx.utils.optional`, so the error names the extra."

## GP-08: Deterministic tools, the LLM steers

**Rule.** Model selection, diagnostics, and search are deterministic code. The
LLM chooses arguments, reads reports, and explains them; it doesn't run
hidden logic (decision D2). Search moves cite the rule and evidence behind
them.

**Why.** Results are reproducible and work with small local models (D1).

**Check.** Partial. The modeling rules live in `harness/knowledge/` as data, and
`harness/check_knowledge.py` fails when a rule lacks evidence, quotes a source
that changed, or names a family that doesn't exist. That the search code uses
those rules, and logs them in the SearchReport lineage, is reviewed from #229 on.

**Fix message.** "Move this decision into a tool with explicit arguments, put
the rule in `harness/knowledge/` with a quoted source, and log it in the
SearchReport lineage."

## GP-09: Privacy is enforced in the tool layer

**Rule.** Every `dmx.agent` tool output passes through the session's privacy
filter (`summaries`, `aliased`, `full`). Prompts are never the control
(decision D8, #221).

**Why.** The LLM must not see raw rows by default.

**Check.** Partial. `ToolRegistry` runs one output filter on every tool unless
the tool declares `returns_data=False`, and
`tests/agent/test_registry.py::test_every_tool_is_filtered_or_declares_no_data`
walks the registry (#219). `dmx.agent.PrivacyFilter` (#221) implements the
levels, and `tests/agent/test_privacy.py` asserts that no value of a sensitive,
ID, or high-cardinality field appears in a result, error, or log line at
`summaries` and `aliased`. `dmx-mcp` always installs it. Limits: TD-29, TD-30.

**Fix message.** "Register this tool with a privacy filter, or declare it
returns no data."

## GP-10: Knowledge lives in the repo, owned by an issue

**Rule.** A decision, plan, or piece of debt that matters is written in a plan,
the debt tracker, a reference, or a decision log, and names a `#NNN` owner or
`untracked` ([`PLANS.md`](PLANS.md)). Plans use repo-root paths.

**Why.** Agents can't use what lives only in chat or in someone's head.

**Check.** Enforced in CI (`harness.yml`): `harness/lint_plans.py` checks front
matter, owners, dates, and debt rows, and `harness/check_links.py` checks links
and repo paths. `harness/check_issue_refs.py` compares issue open/closed state
with plan status, the Progress table, and debt rows. It needs the network, so it
runs weekly rather than on pull requests.

**Fix message.** "Add the owner (`#NNN` or `untracked`) and `updated:` date, or
fix the broken link."

## GP-11: New modules stay small

**Rule.** New modules stay under about 800 lines. The 13 existing files over
1,000 lines (TD-14) may not grow; split them when you next change them
substantially.

**Why.** An agent can read a small file whole and edit it safely.

**Check.** Planned: a ratchet test that records today's sizes and fails when a
file grows past its recorded size or a new file passes 800 lines.

**Fix message.** "Split this module along its class boundaries. Existing large
files are listed in TD-14."

---

## Adding or changing a principle

1. Propose it in a PR that changes this file, with the reason and the check.
2. If the check isn't enforced yet, add a debt row for building it.
3. Mirror a one-line version in `AGENTS.md` only if agents need it in every
   task.
