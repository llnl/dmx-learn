# Modeling knowledge as data

Curated modeling rules, stored as JSON so that code can load them with no extra
dependency. They are the seed for the expert agent's decision logic
([GP-08](../GOLDEN_PRINCIPLES.md): deterministic tools, the LLM steers). When
`dmx.search` ships, these files move to `src/dmx/search/rules/` and the search
driver reads them directly.

Each rule is one edge in one of three small graphs:

| File | Edge | Consumed by | Rules |
|---|---|---|---|
| [`role_families.json`](role_families.json) | field role -> candidate family | #214 candidate table, #213 role inference, `swap_family` moves in #234 | RF-NN |
| [`diagnostic_moves.json`](diagnostic_moves.json) | diagnostic signal -> search move | `propose_moves` and the beam search in #234, diagnostics #230 to #232 | DM-NN |
| [`shape_structures.json`](shape_structures.json) | data shape -> model structure | structure grammar #233, starting points for #234, the orchestrator skill | SS-NN |

## Every rule cites evidence

A rule is only worth following if an agent can see where it came from, and a
rule whose source changes should stop passing. So each rule has:

- `evidence`: a list of `{path, quote}`. `harness/check_knowledge.py` checks that
  the file exists and contains the quote (whitespace is collapsed, so a quote can
  span wrapped lines). Allowed sources: `_references/`, `_benchmarks/`,
  `.codex/skills/`, `harness/exec-plans/`, `docs/`.
- `status`:
  - `documented`: a repo reference states the rule in a form an agent can
    follow today.
  - `proposed`: it comes from the roadmap, and nothing in the repo confirms it
    yet. It must name the issue that will test it in `validate_in`, usually the
    synthetic benchmark suite (#237).
  - `validated`: a benchmark under `_benchmarks/` supports it. No rule is at
    this level yet.
- `issues`: the issues that consume the rule.

Families named by a rule must exist in the capability matrix
([`generated/capability-matrix.json`](../generated/capability-matrix.json)) for
the rule's backend (`stats` unless `backend` says otherwise).

## Reading a rule

```json
{
  "id": "DM-09",
  "diagnostic": "restart_variance",
  "move": "more_restarts",
  "statement": "Mixtures and HMMs have local optima. When seeds disagree, run more restarts ...",
  "status": "documented",
  "evidence": [{"path": "_references/init-suffstats-pseudocounts.md",
                "quote": "the fit quality varies noticeably across random seeds"}],
  "issues": ["#234"]
}
```

Vocabularies (`roles`, `diagnostics`, `moves`, `structures`) sit at the top of each
file. A rule may only use declared entries, and a declared entry must be used.
A vocabulary entry with an `issue` is built by that issue. One without an
`issue` is a signal or move that the references describe but no issue builds yet.
A role with no rule carries a `gap` note that says what is missing.

## Where the roles differ from #212

The role names are the ones in #212. Two roles, `continuous-vector` and
`ranking`, are not in that list but the routing reference covers them, so they
are marked `"in_issue_212": false`. Three roles have no family at all
(`datetime`, `group-key`, `sensitive-flag`), and `binary` has only proposals.
Their `gap` notes are the open questions for #213 and #214.

## Adding or changing a rule

1. Edit the JSON by hand. Take the next free id (`RF-30`, `DM-16`, `SS-17`).
2. Quote the source exactly. If you can't, the rule isn't `documented`: use
   `proposed` and cite where the idea comes from.
3. Run `python harness/check_knowledge.py`.
4. When a reference changes, the check names every rule whose quote no longer
   matches. Re-read the source, then fix the rule or its quote.
5. To promote a `proposed` rule, run the benchmark, write the result in
   `_benchmarks/`, and cite it. The status becomes `validated`.
