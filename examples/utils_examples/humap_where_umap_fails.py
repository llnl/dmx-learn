"""Show two kinds of records where UMAP on raw features fails but humap works.

UMAP needs a fixed-width numeric vector per record and a distance between
those vectors that reflects similarity. Many heterogeneous records offer
neither. ``humap`` fits a mixture to the records as they are and embeds
each record through the fitted model, so it does not need such a vector.

**Scenario 1: sparse records (heavy missingness).** Each record has 12
numeric and 4 categorical fields, but each value is observed with
probability 0.25, so a typical record has about 4 of its 16 values. Four
groups differ by about 1 standard deviation in each numeric field and by
the favoured level of each categorical field. UMAP cannot take missing
values at all; the usual fix (mean imputation plus missing-value
indicators) makes records with the same missing pattern look alike, which
says nothing about their group. The mixture uses ``Optional`` fields, so
each record's posterior combines evidence from whichever fields it has.

**Scenario 2: event sequences that differ only in order.** Each record is a
variable-length sequence over five event types. The four groups use
different transition patterns (cycling forward, cycling backward, repeating
the same event, uniformly random), but every group visits each event type
equally often. A bag-of-events vector (counts plus length) is therefore the
same in distribution for all groups. The mixture of Markov chains learns
the transition patterns from the data. Caveat: bigram counts would rescue
UMAP here, but only because the order structure is known in advance to be
first order; the mixture learns it without that knowledge.

In both scenarios one ``dmx.stats`` mixture with the true number of groups
is fitted and reused by posterior humap and Fisher humap. Posterior humap
uses UMAP's random initialization, because spectral initialization can
fail on near one-hot posteriors (#312). The script prints metrics and
writes ``humap_where_umap_fails.png`` (needs the ``viz`` extra). Run it from
the repository root::

    python examples/utils_examples/humap_where_umap_fails.py

It takes about a minute on a laptop.
"""

import argparse
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans  # type: ignore[import-untyped]
from sklearn.metrics import adjusted_rand_score  # type: ignore[import-untyped]
from sklearn.neighbors import NearestNeighbors  # type: ignore[import-untyped]

from dmx.stats import (
    CategoricalEstimator,
    CompositeEstimator,
    GaussianEstimator,
    MarkovChainDistribution,
    MarkovChainEstimator,
    MixtureEstimator,
    OptionalEstimator,
    PoissonDistribution,
    PoissonEstimator,
)
from dmx.utils.automatic import encode_mixture_data
from dmx.utils.estimation import best_of
from dmx.utils.humap import humap
from dmx.utils.optional import require_optional

NUM_GROUPS = 4
NUM_NUMERIC = 12
NUM_CATEGORICAL = 4
LEVELS = ("p", "q", "r", "s", "t")
OBSERVED = 0.3
SHIFT = 1.5
LEVEL_MASS = 0.7
EVENTS = ("open", "edit", "save", "share", "close")
STEP_MASS = 0.7
MEAN_LENGTH = 10.0
UMAP_KWARGS = {"n_neighbors": 15, "min_dist": 0.1, "init": "random"}
OUTPUT = "humap_where_umap_fails.png"
Record = Tuple[Any, ...]


# --- Scenario 1: sparse records ---------------------------------------------


def sample_sparse(count: int, seed: int) -> Tuple[List[Record], np.ndarray]:
    """Draw records with mostly missing (``None``) fields and their groups.

    Group ``g`` has numeric means ``SHIFT * sign[g, j]`` (unit variance), with
    signs from a 4 x 4 Hadamard matrix tiled across the fields, so every pair
    of groups differs in half of the numeric fields. Group ``g`` favours level
    ``(g + j) % 5`` of categorical field ``j`` with probability ``LEVEL_MASS``.
    """
    rng = np.random.RandomState(seed)
    hadamard = np.array(
        [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=float
    )
    signs = np.tile(hadamard, (1, NUM_NUMERIC // NUM_GROUPS))
    groups = rng.randint(NUM_GROUPS, size=count)
    records: List[Record] = []
    for g in groups:
        values: List[Any] = list(SHIFT * signs[g] + rng.randn(NUM_NUMERIC))
        for j in range(NUM_CATEGORICAL):
            probs = np.full(len(LEVELS), (1.0 - LEVEL_MASS) / (len(LEVELS) - 1))
            probs[(g + j) % len(LEVELS)] = LEVEL_MASS
            values.append(LEVELS[rng.choice(len(LEVELS), p=probs)])
        observed = rng.rand(len(values)) < OBSERVED
        records.append(tuple(v if o else None for v, o in zip(values, observed)))
    return records, groups


def sparse_estimator() -> MixtureEstimator:
    """Return a mixture of composites with an ``Optional`` wrapper per field."""
    fields: List[Any] = [
        OptionalEstimator(GaussianEstimator(), est_prob=True)
        for _ in range(NUM_NUMERIC)
    ]
    fields += [
        OptionalEstimator(CategoricalEstimator(pseudo_count=1.0), est_prob=True)
        for _ in range(NUM_CATEGORICAL)
    ]
    return MixtureEstimator(
        [CompositeEstimator(tuple(fields))] * NUM_GROUPS, pseudo_count=1.0
    )


def sparse_raw_features(records: Sequence[Record]) -> np.ndarray:
    """Return mean-imputed standardized numbers, one-hot levels and indicators.

    Missing numbers become 0 after standardization, missing levels an
    all-zero one-hot block, and one indicator column per field marks what
    was observed.
    """
    numeric = np.array(
        [[np.nan if v is None else v for v in r[:NUM_NUMERIC]] for r in records]
    )
    observed = ~np.isnan(numeric)
    mean, std = np.nanmean(numeric, axis=0), np.nanstd(numeric, axis=0)
    numeric = np.where(observed, (numeric - mean) / std, 0.0)
    onehot = np.zeros((len(records), NUM_CATEGORICAL * len(LEVELS)))
    level_seen = np.zeros((len(records), NUM_CATEGORICAL))
    for i, record in enumerate(records):
        for j, level in enumerate(record[NUM_NUMERIC:]):
            if level is not None:
                onehot[i, j * len(LEVELS) + LEVELS.index(level)] = 1.0
                level_seen[i, j] = 1.0
    return np.hstack([numeric, onehot, observed.astype(float), level_seen])


def try_umap_with_missing(records: Sequence[Record], seed: int) -> str:
    """Run UMAP on the numeric fields with NaN for missing values.

    Returns:
        The error UMAP raises, as text.
    """
    umap = require_optional("umap", "optional", "humap_where_umap_fails")
    numeric = np.array(
        [[np.nan if v is None else v for v in r[:NUM_NUMERIC]] for r in records]
    )
    try:
        umap.UMAP(random_state=seed).fit_transform(numeric)
    except ValueError as error:
        return f"{type(error).__name__}: {str(error).splitlines()[0]}"
    return "no error"


# --- Scenario 2: order-only event sequences -----------------------------------


def _transitions(kind: str) -> Dict[str, Dict[str, float]]:
    """Return a transition map whose stationary distribution is uniform."""
    count = len(EVENTS)
    rest = (1.0 - STEP_MASS) / (count - 1)
    table: Dict[str, Dict[str, float]] = {}
    for i, event in enumerate(EVENTS):
        if kind == "uniform":
            table[event] = {e: 1.0 / count for e in EVENTS}
            continue
        target = {"forward": i + 1, "backward": i - 1, "repeat": i}[kind] % count
        table[event] = {
            e: STEP_MASS if k == target else rest for k, e in enumerate(EVENTS)
        }
    return table


def sample_sequences(count: int, seed: int) -> Tuple[List[Any], np.ndarray]:
    """Draw event sequences from four Markov chains and their groups."""
    rng = np.random.RandomState(seed)
    start = {e: 1.0 / len(EVENTS) for e in EVENTS}
    chains = [
        MarkovChainDistribution(
            start, _transitions(kind), len_dist=PoissonDistribution(MEAN_LENGTH)
        )
        for kind in ("forward", "backward", "repeat", "uniform")
    ]
    groups = rng.randint(NUM_GROUPS, size=count)
    records: List[Any] = [None] * count
    for g, chain in enumerate(chains):
        rows = np.flatnonzero(groups == g)
        draws = chain.sampler(seed=int(rng.randint(2**31))).sample(len(rows))
        for row, sequence in zip(rows, draws):
            records[row] = list(sequence)
    return records, groups


def sequence_estimator() -> MixtureEstimator:
    """Return a mixture of Markov chains with Poisson lengths."""
    return MixtureEstimator(
        [MarkovChainEstimator(len_estimator=PoissonEstimator())] * NUM_GROUPS,
        pseudo_count=1.0,
    )


def sequence_raw_features(records: Sequence[Any]) -> np.ndarray:
    """Return standardized event counts and length (a bag of events)."""
    counts = np.array([[seq.count(e) for e in EVENTS] for seq in records], float)
    features = np.hstack([counts, counts.sum(axis=1, keepdims=True)])
    scaled = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-12)
    return np.asarray(scaled, dtype=float)


# --- Shared -------------------------------------------------------------------


def fit_mixture(records: Sequence[Any], estimator: Any, seed: int) -> Any:
    """Fit ``estimator`` with EM from several random starts."""
    _, model = best_of(
        records,
        None,
        estimator,
        trials=8,
        max_its=200,
        init_p=0.1,
        delta=1.0e-6,
        rng=np.random.RandomState(seed),
        verbose=False,
    )
    return model


def knn_agreement(coords: np.ndarray, labels: np.ndarray, k: int = 15) -> float:
    """Return the mean fraction of each point's ``k`` neighbours in its group."""
    index = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    neighbours = index.kneighbors(coords, return_distance=False)[:, 1:]
    return float(np.mean(labels[neighbours] == labels[:, None]))


def cluster_ari(coords: np.ndarray, labels: np.ndarray, seed: int) -> float:
    """Return the ARI of k-means on the coordinates against ``labels``."""
    found = KMeans(n_clusters=NUM_GROUPS, n_init=10, random_state=seed).fit_predict(
        coords
    )
    return float(adjusted_rand_score(labels, found))


def run_scenario(
    records: Sequence[Any],
    groups: np.ndarray,
    estimator: Any,
    raw_features: Callable[[Sequence[Any]], np.ndarray],
    seed: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, float]], float]:
    """Embed one scenario three ways and score each against the groups.

    Returns:
        Coordinates by method, metrics by method, and the ARI of the fitted
        mixture's most probable component against the true groups.
    """
    model = fit_mixture(records, estimator, seed)
    posteriors = np.asarray(model.seq_posterior(encode_mixture_data(records, model)))
    fit_ari = float(adjusted_rand_score(groups, posteriors.argmax(axis=1)))

    umap_kwargs = {**UMAP_KWARGS, "random_state": seed}
    umap = require_optional("umap", "optional", "humap_where_umap_fails")
    coords = {
        "UMAP on raw features": np.asarray(
            umap.UMAP(**umap_kwargs).fit_transform(raw_features(records))
        ),
        "Posterior humap": np.asarray(
            humap(
                records, mix_model=model, umap_kwargs=dict(umap_kwargs), verbose=False
            )[0]
        ),
        "Fisher humap": np.asarray(
            humap(
                records,
                mix_model=model,
                umap_kwargs=dict(umap_kwargs),
                verbose=False,
                representation="fisher",
            )[0]
        ),
    }
    metrics = {
        name: {
            "kNN agreement": knn_agreement(points, groups),
            "k-means ARI": cluster_ari(points, groups, seed),
        }
        for name, points in coords.items()
    }
    return coords, metrics, fit_ari


def plot(
    path: str,
    rows: Sequence[Tuple[str, Dict[str, np.ndarray], np.ndarray, Dict[str, Any]]],
) -> None:
    """Write one row of panels per scenario, colored by true group."""
    plt = require_optional("matplotlib.pyplot", "viz", "humap_where_umap_fails")
    palette = np.array(["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"])
    figure, axes = plt.subplots(len(rows), 3, figsize=(13, 4.4 * len(rows)))
    for row, (title, coords, groups, metrics) in enumerate(rows):
        for column, (name, points) in enumerate(coords.items()):
            axis = axes[row, column]
            axis.scatter(
                points[:, 0], points[:, 1], c=palette[groups], s=4, linewidths=0
            )
            axis.set_xticks([])
            axis.set_yticks([])
            values = metrics[name]
            axis.set_title(
                f"{title}: {name}\nkNN agreement {values['kNN agreement']:.2f}, "
                f"k-means ARI {values['k-means ARI']:.2f}",
                fontsize=10,
            )
    figure.suptitle("Colored by true group (4 groups; chance kNN agreement 0.25)")
    figure.tight_layout()
    figure.savefig(path, dpi=130)


def main() -> None:
    """Run both scenarios, print metrics and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=2000, help="records per scenario")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", default=OUTPUT)
    args = parser.parse_args()

    sparse, sparse_groups = sample_sparse(args.n, args.seed)
    observed = np.mean([sum(v is not None for v in r) for r in sparse])
    print(
        f"Scenario 1: {args.n} records, {observed:.1f} of "
        f"{NUM_NUMERIC + NUM_CATEGORICAL} fields observed on average."
    )
    print(f"  UMAP on the raw values: {try_umap_with_missing(sparse, args.seed)}")
    sequences, sequence_groups = sample_sequences(args.n, args.seed)
    print(f"Scenario 2: {args.n} event sequences, mean length {MEAN_LENGTH:g}.")

    rows = []
    for title, records, groups, estimator, raw in (
        ("Sparse", sparse, sparse_groups, sparse_estimator(), sparse_raw_features),
        (
            "Sequences",
            sequences,
            sequence_groups,
            sequence_estimator(),
            sequence_raw_features,
        ),
    ):
        coords, metrics, fit_ari = run_scenario(
            records, groups, estimator, raw, args.seed
        )
        print(f"\n{title}: fitted mixture vs true groups, ARI {fit_ari:.2f}")
        print(f"  {'method':22s} {'kNN agreement':>14s} {'k-means ARI':>12s}")
        for name, values in metrics.items():
            print(
                f"  {name:22s} {values['kNN agreement']:14.3f} "
                f"{values['k-means ARI']:12.3f}"
            )
        rows.append((title, coords, groups, metrics))

    plot(args.output, rows)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
