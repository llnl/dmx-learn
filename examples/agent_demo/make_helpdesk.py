"""Generate the helpdesk tickets table for the "bring your own CSV" demo.

The table is synthetic and seeded, so a fixed seed always writes the same bytes.
Four ticket types are planted, and the true type is written to a separate answer
key, never into the demo table. Each column is built to trigger one rule of
``dmx.tabular.infer_schema`` (see ``harness/exec-plans/completed/byo-csv-demo.md``).

Usage::

    python examples/agent_demo/make_helpdesk.py [--seed 2026] [--n-rows 2500]
        [--out-dir data/helpdesk]

The vocabularies are small and closed, and every item is frequent, so a held-out
split almost never holds a category that training lacks (such a value would make
the held-out score infinite).
"""

import argparse
import csv
import datetime as dt
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from numpy.random import RandomState

from dmx.utils.seeding import resolve_seed

DEFAULT_SEED = 2026
DEFAULT_N_ROWS = 2500
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "helpdesk"

TYPES = ("password_lockout", "vpn_outage", "hardware_failure", "software_install")
WEIGHTS = (0.35, 0.25, 0.20, 0.20)

COLUMNS = (
    "ticket_id",
    "user_name",
    "opened_at",
    "priority",
    "escalated",
    "reopen_count",
    "resolution_hours",
    "csat_delta",
    "tags",
    "steps",
    "description",
    "department",
    "site",
    "legacy_code",
)

PRIORITIES = ("low", "medium", "high", "critical")
DEPARTMENTS = ("finance", "engineering", "sales", "hr", "operations", "legal")
TAG_VOCAB = (
    "password",
    "mfa",
    "account",
    "vpn",
    "network",
    "remote",
    "hardware",
    "laptop",
    "replace",
    "software",
    "license",
    "install",
    "email",
    "printer",
    "other",
)

# Per type: probabilities over (priority), P(escalated), mean reopen count,
# median resolution hours, csat mean, core tags, day-of-week weights (Mon..Sun),
# department weights.
PROFILE: Dict[str, Dict[str, Any]] = {
    "password_lockout": {
        "priority": (0.30, 0.45, 0.20, 0.05),
        "escalated": 0.05,
        "reopen": 1.0,
        "hours": 0.5,
        "csat": 0.6,
        "tags": ("password", "mfa", "account"),
        "dow": (1, 1, 1, 1, 1, 1, 1),
        "dept": (0.15, 0.20, 0.20, 0.15, 0.20, 0.10),
    },
    "vpn_outage": {
        "priority": (0.05, 0.25, 0.45, 0.25),
        "escalated": 0.70,
        "reopen": 4.0,
        "hours": 4.0,
        "csat": -0.8,
        "tags": ("vpn", "network", "remote"),
        "dow": (3, 3, 3, 3, 3, 0.2, 0.2),
        "dept": (0.10, 0.35, 0.15, 0.05, 0.30, 0.05),
    },
    "hardware_failure": {
        "priority": (0.10, 0.40, 0.35, 0.15),
        "escalated": 0.30,
        "reopen": 8.0,
        "hours": 48.0,
        "csat": -1.4,
        "tags": ("hardware", "laptop", "replace"),
        "dow": (6, 2, 1.5, 1.5, 1.5, 0.3, 0.3),
        "dept": (0.20, 0.15, 0.25, 0.15, 0.15, 0.10),
    },
    "software_install": {
        "priority": (0.45, 0.35, 0.15, 0.05),
        "escalated": 0.06,
        "reopen": 2.0,
        "hours": 8.0,
        "csat": 0.1,
        "tags": ("software", "license", "install"),
        "dow": (1, 2.5, 4, 2.5, 1, 0.2, 0.2),
        "dept": (0.10, 0.30, 0.10, 0.10, 0.10, 0.30),
    },
}

# Words that describe a ticket type, then words shared by every type.
TYPE_WORDS: Dict[str, Tuple[str, ...]] = {
    "password_lockout": (
        "locked",
        "password",
        "reset",
        "login",
        "mfa",
        "expired",
        "token",
        "authenticator",
        "unlock",
        "forgot",
        "sso",
        "code",
        "denied",
        "retry",
        "security",
    ),
    "vpn_outage": (
        "vpn",
        "connect",
        "drop",
        "remote",
        "tunnel",
        "gateway",
        "timeout",
        "disconnects",
        "latency",
        "client",
        "route",
        "dns",
        "home",
        "wifi",
        "network",
    ),
    "hardware_failure": (
        "screen",
        "battery",
        "broken",
        "laptop",
        "replace",
        "cracked",
        "keyboard",
        "dead",
        "charger",
        "fan",
        "hinge",
        "drive",
        "overheating",
        "docking",
        "monitor",
    ),
    "software_install": (
        "install",
        "license",
        "request",
        "update",
        "version",
        "approve",
        "package",
        "download",
        "upgrade",
        "seat",
        "needs",
        "tool",
        "plugin",
        "setup",
        "application",
    ),
}
COMMON_WORDS: Tuple[str, ...] = tuple(
    """
    please help urgent cannot unable since this morning yesterday again still not
    working issue problem user after tried several times error message shows
    when starting trying access system need support team asap thanks hello
    getting stuck blocked meeting today week client call deadline project office
    building floor desk email print file folder shared drive account company
    work laptop team manager new old slow fast wrong right sometimes always never
    every day time later soon quickly thank ticket open waiting response update
    status check follow report found noticed started happens often
    """.split()
)

# Step sequences. Each entry is a list of (probability, steps).
STEP_PATHS: Dict[str, List[Tuple[float, Tuple[str, ...]]]] = {
    "password_lockout": [
        (0.85, ("triage", "reset", "verify")),
        (0.10, ("triage", "reset", "reset", "verify")),
        (0.05, ("triage", "assign", "reset", "verify")),
    ],
    "vpn_outage": [
        (0.50, ("triage", "assign", "diagnose", "fix", "verify")),
        (0.25, ("triage", "assign", "diagnose", "fix", "diagnose", "fix", "verify")),
        (0.15, ("triage", "assign", "diagnose", "fix", "fix", "verify")),
        (0.10, ("triage", "diagnose", "fix", "verify")),
    ],
    "hardware_failure": [
        (0.80, ("triage", "assign", "order", "replace", "verify")),
        (0.12, ("triage", "assign", "diagnose", "order", "replace", "verify")),
        (0.08, ("triage", "assign", "order", "replace", "fix", "verify")),
    ],
    "software_install": [
        (0.80, ("triage", "approve", "install", "verify")),
        (0.12, ("triage", "approve", "install", "install", "verify")),
        (0.08, ("triage", "assign", "approve", "install", "verify")),
    ],
}

SURNAMES = (
    "smith",
    "jones",
    "garcia",
    "chen",
    "patel",
    "kim",
    "nguyen",
    "lopez",
    "brown",
    "davis",
    "miller",
    "wilson",
    "moore",
    "taylor",
    "anderson",
    "thomas",
    "jackson",
    "white",
    "harris",
    "martin",
    "lee",
    "walker",
    "hall",
    "allen",
    "young",
    "king",
    "wright",
    "scott",
    "green",
    "baker",
    "adams",
    "nelson",
    "hill",
    "campbell",
    "mitchell",
    "roberts",
    "carter",
    "phillips",
    "evans",
    "turner",
)

START = dt.datetime(2026, 1, 5)  # a Monday
N_WEEKS = 26  # about six months


def _choice(rng: RandomState, probs: Sequence[float]) -> int:
    p = np.asarray(probs, dtype=np.float64)
    return int(rng.choice(len(p), p=p / p.sum()))


def _tags(rng: RandomState, kind: str) -> str:
    core = PROFILE[kind]["tags"]
    others = [t for t in TAG_VOCAB if t not in core]
    chosen: List[str] = []
    for _ in range(int(rng.randint(2, 4))):
        pool = core if rng.rand() < 0.85 else others
        options = [t for t in pool if t not in chosen]
        chosen.append(options[int(rng.randint(len(options)))])
    return "|".join(chosen)


def _steps(rng: RandomState, kind: str) -> str:
    paths = STEP_PATHS[kind]
    return ",".join(paths[_choice(rng, [p for p, _ in paths])][1])


def _description(rng: RandomState, kind: str) -> str:
    words = TYPE_WORDS[kind]
    out = []
    for _ in range(int(rng.randint(6, 16))):
        if rng.rand() < 0.45:
            out.append(words[int(rng.randint(len(words)))])
        else:
            out.append(COMMON_WORDS[int(rng.randint(len(COMMON_WORDS)))])
    return " ".join(out)


def _opened_at(rng: RandomState, kind: str) -> str:
    week = int(rng.randint(N_WEEKS))
    day = _choice(rng, PROFILE[kind]["dow"])
    when = START + dt.timedelta(
        weeks=week,
        days=day,
        hours=8 + int(rng.randint(10)),
        minutes=int(rng.randint(60)),
    )
    return when.strftime("%Y-%m-%d %H:%M")


def _user_names(rng: RandomState, n_rows: int) -> List[str]:
    names: List[str] = []
    seen = set()
    while len(names) < n_rows:
        initial = chr(ord("a") + int(rng.randint(26)))
        name = f"{initial}.{SURNAMES[int(rng.randint(len(SURNAMES)))]}"
        name += str(int(rng.randint(10, 10000)))
        if name not in seen:
            seen.add(name)
            names.append(name)
    return names


def generate(
    seed: int = DEFAULT_SEED, n_rows: int = DEFAULT_N_ROWS
) -> Tuple[List[List[str]], List[List[str]]]:
    """Build the demo table and its answer key.

    Args:
        seed: Seed of the private ``RandomState``. The same seed and row count
            give the same table.
        n_rows: Number of tickets.

    Returns:
        ``(rows, key)``: the table rows (one list of strings per ticket, ordered
        by ``opened_at``, empty string for a missing value) and the answer key
        rows ``[ticket_id, true_type]``.
    """
    rng = RandomState(resolve_seed(seed))
    names = _user_names(rng, n_rows)
    tickets = []
    for i in range(n_rows):
        kind = TYPES[_choice(rng, WEIGHTS)]
        prof = PROFILE[kind]
        hours = max(0.01, float(np.exp(np.log(prof["hours"]) + 0.5 * rng.randn())))
        dept = ""
        if rng.rand() >= 0.30:
            dept = DEPARTMENTS[_choice(rng, prof["dept"])]
        tickets.append(
            (
                _opened_at(rng, kind),
                kind,
                [
                    names[i],
                    "",  # opened_at, filled in below
                    PRIORITIES[_choice(rng, prof["priority"])],
                    "yes" if rng.rand() < prof["escalated"] else "no",
                    str(int(rng.poisson(prof["reopen"]))),
                    f"{hours:.2f}",
                    f"{prof['csat'] + 0.8 * rng.randn():.2f}",
                    _tags(rng, kind),
                    _steps(rng, kind),
                    _description(rng, kind),
                    dept,
                    "HQ",
                    "",
                ],
            )
        )
    tickets.sort(key=lambda t: t[0])
    rows, key = [], []
    for i, (opened, kind, rest) in enumerate(tickets):
        ticket_id = str(100000 + i)
        rest[1] = opened
        rows.append([ticket_id] + rest)
        key.append([ticket_id, kind])
    return rows, key


def write(out_dir: Path, rows: List[List[str]], key: List[List[str]]) -> None:
    """Write ``helpdesk.csv`` and ``answer_key.csv`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, header, body in (
        ("helpdesk.csv", COLUMNS, rows),
        ("answer_key.csv", ("ticket_id", "true_type"), key),
    ):
        with open(out_dir / name, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(body)


def main() -> None:
    """Parse the command line, report the seed, and write the two files."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-rows", type=int, default=DEFAULT_N_ROWS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    seed = resolve_seed(args.seed)
    rows, key = generate(seed, args.n_rows)
    write(args.out_dir, rows, key)
    print(f"seed={seed} n_rows={len(rows)} wrote {args.out_dir}")


if __name__ == "__main__":
    main()
