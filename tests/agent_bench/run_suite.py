"""Offline driver for the synthetic suite (#237).

Run ``python -m tests.agent_bench.run_suite`` for the fast subset, or add
``--full`` for larger cases and several seeds. Results go to ``--out``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from tests.agent_bench.runner import run_suite, to_markdown, write_table

DEFAULT_OUT = Path("_benchmarks/synthetic_suite")
FULL_SEEDS = (0, 1, 2, 3, 4)
FULL_N_TRAIN = 1000


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the suite and write the results table.

    Args:
        argv: Command-line arguments (default ``sys.argv``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="larger cases, 5 seeds")
    parser.add_argument("--seed", type=int, default=None, help="single seed")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    seeds = (
        (args.seed,) if args.seed is not None else (FULL_SEEDS if args.full else (0,))
    )
    rows = (
        run_suite(seeds=seeds, n_train=FULL_N_TRAIN)
        if args.full
        else run_suite(seeds=seeds)
    )
    md, csv_path = write_table(rows, args.out)
    # CLI entry point: the table is the program's output.
    print(to_markdown(rows) + f"\nWrote {md} and {csv_path} (seeds {list(seeds)}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
