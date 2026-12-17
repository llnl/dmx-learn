"""Baseline comparison report for the synthetic suite (#238).

One command regenerates it::

    python -m tests.agent_bench.report            # full: 5 seeds, n_train 1000
    python -m tests.agent_bench.report --fast     # one seed, small cases

It runs ``get_dpm_mixture``, ``structure_search`` and the external baselines
(:mod:`tests.agent_bench.baselines`) on the suite, writes ``baselines.md`` and
``baselines.csv``, and states the headline claim of the Epic 5 exit criterion with the
observed win rate, whatever it is.

A *win* is a (case, seed) run where the subject (``structure_search``) has the
highest held-out log-likelihood of all methods. The claim is *supported* when the
subject wins a majority of the cases, where a case is won if it wins more than half
of its seeds.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from tests.agent_bench.baselines import external_methods
from tests.agent_bench.runner import (
    METHODS,
    Method,
    Row,
    run_suite,
    to_markdown,
    write_table,
)

__all__ = ["WinSummary", "summarize", "headline", "render", "main"]

SUBJECT = "structure_search"
DEFAULT_OUT = Path("_benchmarks/synthetic_suite")
FULL_SEEDS = (0, 1, 2, 3, 4)
FULL_N_TRAIN = 1000
STEM = "baselines"

CAVEATS = """\
## How the numbers are comparable

- **Held-out LL** is the mean log-likelihood per held-out record, on the records'
  own scale. `get_dpm_mixture` and `structure_search` are exact. `stepmix` is a
  proper log-likelihood too (its `gaussian_full` and `categorical` measurement
  models; counts are treated as categorical because StepMix has no Poisson).
- **One-hot sklearn rows** (`onehot_gmm`, `onehot_bgmm`) fit a Gaussian mixture to
  standardized data with one-hot dummies (last level dropped) and numeric counts.
  The density is mapped back by the change of variables
  `log p(x) = log q(z) - sum_j log std_j`. Counts and dummies are discrete, so each
  gets seeded `U[0, 1)` noise (dequantization); the reported value is then an
  estimate of a lower bound on the log-likelihood of the discrete model (Jensen).
  The noise also stops a component from collapsing on a dummy column, which would
  inflate the density. A lower bound understates a true pmf, so these two rows are
  approximate and may be somewhat pessimistic.
- **K** is chosen by BIC over 1..10 (`onehot_gmm`, `stepmix`), by the Dirichlet
  process prior with weights above 0.01 (`onehot_bgmm`), and by the method's own
  search (`get_dpm_mixture`, `structure_search`).
- **Structure** uses the D23 score. Methods without field blocks (every baseline
  and `get_dpm_mixture`) are scored on K alone, so on `dependent_fields` the
  structure score is not a fair measure of the block partition for them.
- **ARI** is NaN when a model has no single latent class.
"""


@dataclass(frozen=True)
class WinSummary:
    """How often the subject has the best held-out log-likelihood.

    Attributes:
        subject: Method under test.
        runs: Number of (case, seed) runs.
        wins: Runs where the subject is strictly best of all methods.
        by_case: Case to ``(wins, seeds)``.
        cases_won: Cases where the subject wins more than half of the seeds.
        vs: Other method to ``(runs where subject has the higher LL, runs)``.
    """

    subject: str
    runs: int
    wins: int
    by_case: Dict[str, Tuple[int, int]]
    cases_won: int
    vs: Dict[str, Tuple[int, int]]

    @property
    def supported(self) -> bool:
        """True when the subject wins a majority of the cases."""
        return 2 * self.cases_won > len(self.by_case)


def summarize(rows: Sequence[Row], subject: str = SUBJECT) -> WinSummary:
    """Count wins of ``subject`` over the other methods.

    Args:
        rows: Result rows of every method on every (case, seed).
        subject: The method whose wins are counted.

    Returns:
        The summary.

    Raises:
        ValueError: If ``subject`` has no rows.
    """
    groups: Dict[Tuple[str, int], Dict[str, float]] = defaultdict(dict)
    for r in rows:
        groups[(r.case, r.seed)][r.method] = r.heldout_ll
    by_case: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    vs: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for (case, _), lls in groups.items():
        if subject not in lls:
            continue
        mine = lls[subject]
        others = {m: v for m, v in lls.items() if m != subject}
        won = all(mine > v for v in others.values())
        by_case[case][0] += int(won)
        by_case[case][1] += 1
        for m, v in others.items():
            vs[m][0] += int(mine > v)
            vs[m][1] += 1
    if not by_case:
        raise ValueError(f"No rows for method {subject!r}.")
    cases = {c: (w, n) for c, (w, n) in by_case.items()}
    return WinSummary(
        subject,
        sum(n for _, n in cases.values()),
        sum(w for w, _ in cases.values()),
        cases,
        sum(1 for w, n in cases.values() if 2 * w > n),
        {m: (a, b) for m, (a, b) in vs.items()},
    )


def headline(s: WinSummary) -> str:
    """State the search claim with the observed win rate.

    Args:
        s: Summary from :func:`summarize`.

    Returns:
        One paragraph saying whether the claim is supported, with the counts.
    """
    verdict = "SUPPORTED" if s.supported else "NOT SUPPORTED"
    per = "; ".join(f"{m}: {a} of {b}" for m, (a, b) in sorted(s.vs.items()))
    return (
        f"**Claim ({verdict}):** `{s.subject}` has the best held-out "
        f"log-likelihood of all methods in {s.wins} of {s.runs} runs "
        f"({100.0 * s.wins / s.runs:.0f}%) and wins {s.cases_won} of "
        f"{len(s.by_case)} cases (a case is won with more than half of its seeds; "
        f"the claim needs more than half of the cases). Runs where `{s.subject}` "
        f"beats each method: {per}."
    )


def _mean_table(rows: Sequence[Row]) -> str:
    cells: Dict[Tuple[str, str], List[Row]] = defaultdict(list)
    methods: List[str] = []
    cases: List[str] = []
    for r in rows:
        cells[(r.case, r.method)].append(r)
        if r.method not in methods:
            methods.append(r.method)
        if r.case not in cases:
            cases.append(r.case)
    head = "| case | " + " | ".join(methods) + " |"
    lines = [head, "|" + "---|" * (len(methods) + 1)]
    for c in cases:
        out = []
        for m in methods:
            rs = cells[(c, m)]
            ll = np.mean([r.heldout_ll for r in rs])
            st = np.mean([r.structure for r in rs])
            ex = np.mean([r.k_exact for r in rs])
            out.append(f"{ll:.3f}, {st:.2f}, {ex:.2f}")
        lines.append(f"| `{c}` | " + " | ".join(out) + " |")
    return "\n".join(lines) + "\n"


def render(rows: Sequence[Row], seeds: Sequence[int]) -> str:
    """Render the report as Markdown (no timings, so reruns are identical).

    Args:
        rows: Result rows.
        seeds: Seeds that were run.

    Returns:
        The Markdown text.
    """
    s = summarize(rows)
    wins = "\n".join(
        f"| `{c}` | {w} of {n} | {'yes' if 2 * w > n else 'no'} |"
        for c, (w, n) in s.by_case.items()
    )
    stripped = [_no_time(r) for r in rows]
    return (
        "# Baselines on the synthetic suite (#238)\n\n"
        "Generated by `python -m tests.agent_bench.report`; do not edit.\n"
        f"Seeds: {list(seeds)}.\n\n"
        f"{headline(s)}\n\n"
        "| case | seeds won | case won |\n|---|---|---|\n"
        f"{wins}\n\n"
        "## Mean per case (held-out LL, structure score, exact K)\n\n"
        f"{_mean_table(rows)}\n"
        f"{CAVEATS}\n"
        "## All runs\n\n"
        f"{to_markdown(stripped)}"
    )


def _no_time(row: Row) -> Row:
    return replace(row, seconds=0.0)


def main(
    argv: Optional[Sequence[str]] = None, methods: Optional[Dict[str, Method]] = None
) -> int:
    """Run the suite with the baselines and write the report.

    Args:
        argv: Command-line arguments (default ``sys.argv``).
        methods: Methods to run; defaults to the suite's methods and the baselines.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="one seed, small cases")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    seeds = (0,) if args.fast else FULL_SEEDS
    all_methods = methods or {**METHODS, **external_methods()}
    rows = (
        run_suite(seeds=seeds, methods=all_methods)
        if args.fast
        else run_suite(seeds=seeds, methods=all_methods, n_train=FULL_N_TRAIN)
    )
    write_table(rows, args.out, STEM)
    text = render(rows, seeds)
    (args.out / f"{STEM}.md").write_text(text, encoding="utf-8")
    # CLI entry point: the headline is the program's output.
    print(headline(summarize(rows)) + f"\nWrote {args.out / STEM}.md and .csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
