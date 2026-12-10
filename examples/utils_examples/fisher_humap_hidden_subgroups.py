"""Show Fisher humap separating subgroups that a coarse mixture merges.

The first ``K`` columns of the Fisher features are the posterior block
``sqrt(z)``, so Fisher humap adds nothing between groups the mixture already
puts in different components. It helps when the mixture *merges* groups:
records of one component all have ``z`` close to the same one-hot vector, so
posterior humap draws them as one blob, while their whitened scores still
differ, so Fisher humap pulls the hidden subgroups apart.

The data has three well-separated super-clusters, each made of two hidden
subgroups (six true groups). Records are ``(x, y, level, count, tokens)``.
Within a super-cluster the subgroups overlap in every field:

- ``x`` shifted by 2 standard deviations;
- ``level`` puts 60% on levels {a, b} in one subgroup and on {c, d} in the
  other;
- ``count`` is Poisson with rate 4 or 10;
- ``tokens`` puts 60% on a different pair of tokens.

No single column separates them, but the evidence adds up across fields.
Lower the shifts (the module constants ``X_SHIFT``, ``RATES``,
``LEVEL_MASS`` and ``TOKEN_MASS``) for a harder, more overlapped version.

For each ``K`` in a sweep, one ``dmx.stats`` composite mixture is fitted and
reused (never refit) by posterior humap and Fisher humap. A UMAP on raw
features (standardized numbers, one-hot level, token counts) is the
baseline. Posterior humap uses UMAP's random initialization, because its
spectral initialization can fail on near one-hot posteriors (#312).
Metrics are computed on the six hidden subgroups and on the three
super-clusters. The script prints a table and writes
``fisher_humap_hidden_subgroups.png`` (needs the ``viz`` extra). Run it from
the repository root::

    python examples/utils_examples/fisher_humap_hidden_subgroups.py

It takes a few minutes on a laptop; ``--n 1000 --seeds 1 --ks 3 6`` is a
quick check.
"""

import argparse
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans  # type: ignore[import-untyped]
from sklearn.metrics import adjusted_rand_score  # type: ignore[import-untyped]
from sklearn.neighbors import NearestNeighbors  # type: ignore[import-untyped]

from dmx.stats import (
    CategoricalDistribution,
    CategoricalEstimator,
    CompositeDistribution,
    CompositeEstimator,
    GaussianDistribution,
    GaussianEstimator,
    MixtureDistribution,
    MixtureEstimator,
    PoissonDistribution,
    PoissonEstimator,
    SequenceDistribution,
    SequenceEstimator,
)
from dmx.utils.automatic import encode_mixture_data
from dmx.utils.estimation import best_of, optimize
from dmx.utils.humap import humap
from dmx.utils.optional import require_optional

LEVELS = ("a", "b", "c", "d", "e", "f")
TOKENS = ("login", "read", "write", "delete", "admin", "query", "export", "sync")
FIELDS = ("x", "y", "level", "count", "tokens")
SUPER_CENTERS = ((-20.0, -12.0), (20.0, -12.0), (0.0, 23.0))
SD = 1.5
X_SHIFT = 2.0 * SD
RATES = (4.0, 10.0)
LEVEL_MASS = 0.6
TOKEN_MASS = 0.6
UMAP_KWARGS = {"n_neighbors": 15, "min_dist": 0.1, "init": "random"}
OUTPUT = "fisher_humap_hidden_subgroups.png"
METHODS = ("posterior", "fisher", "raw")


def _favouring(names: Sequence[str], favoured: Sequence[int], mass: float) -> Dict:
    """Return probabilities that put ``mass`` evenly on the ``favoured`` names."""
    probs = np.full(len(names), (1.0 - mass) / (len(names) - len(favoured)))
    probs[list(favoured)] = mass / len(favoured)
    return dict(zip(names, probs))


def make_components() -> List[CompositeDistribution]:
    """Return the six generating components, two per super-cluster.

    Component ``2 * s + h`` is hidden subgroup ``h`` of super-cluster ``s``.
    """
    components = []
    for cx, cy in SUPER_CENTERS:
        for h in (0, 1):
            components.append(
                CompositeDistribution(
                    (
                        GaussianDistribution(cx + (h - 0.5) * X_SHIFT, SD**2),
                        GaussianDistribution(cy, SD**2),
                        CategoricalDistribution(
                            _favouring(LEVELS, (2 * h, 2 * h + 1), LEVEL_MASS)
                        ),
                        PoissonDistribution(RATES[h]),
                        SequenceDistribution(
                            CategoricalDistribution(
                                _favouring(TOKENS, (2 * h, 2 * h + 1), TOKEN_MASS)
                            ),
                            len_dist=PoissonDistribution(3.0),
                        ),
                    )
                )
            )
    return components


def sample_records(
    count: int, seed: int
) -> Tuple[List[Tuple[Any, ...]], np.ndarray, np.ndarray]:
    """Draw records with equal group weights.

    Returns:
        The records, each record's hidden subgroup (``0..5``) and its
        super-cluster (``0..2``).
    """
    rng = np.random.RandomState(seed)
    components = make_components()
    groups = rng.randint(len(components), size=count)
    samplers = [c.sampler(seed=int(rng.randint(2**31))) for c in components]
    records: List[Tuple[Any, ...]] = [()] * count
    for k, sampler in enumerate(samplers):
        rows = np.flatnonzero(groups == k)
        for row, record in zip(rows, sampler.sample(len(rows))):
            records[row] = tuple(record)
    return records, groups, groups // 2


def _component_estimator() -> CompositeEstimator:
    """Return the estimator of one composite component."""
    return CompositeEstimator(
        (
            GaussianEstimator(),
            GaussianEstimator(),
            CategoricalEstimator(pseudo_count=1.0),
            PoissonEstimator(),
            SequenceEstimator(
                CategoricalEstimator(pseudo_count=1.0),
                len_estimator=PoissonEstimator(),
            ),
        )
    )


def fit_mixture(records: Sequence[Any], num_components: int, seed: int) -> Any:
    """Fit a ``num_components`` composite mixture and keep the best start.

    EM runs from random starts (``best_of``) and from a k-means start on the
    raw features; the fit with the higher log likelihood is returned. Random
    starts alone can settle in a poor optimum that merges distant
    super-clusters.
    """
    estimator = MixtureEstimator(
        [_component_estimator()] * num_components, pseudo_count=1.0
    )
    _, random_start = best_of(
        records,
        None,
        estimator,
        trials=5,
        max_its=200,
        init_p=0.1,
        delta=1.0e-6,
        rng=np.random.RandomState(seed),
        verbose=False,
    )

    labels = KMeans(
        n_clusters=num_components, n_init=10, random_state=seed
    ).fit_predict(raw_features(records))
    components, weights = [], []
    for k in range(num_components):
        members = [r for r, label in zip(records, labels) if label == k]
        components.append(
            optimize(
                members,
                _component_estimator(),
                max_its=1,
                init_p=1.0,
                seed=seed,
                verbose=False,
            )
        )
        weights.append(len(members) / len(records))
    kmeans_start = optimize(
        records,
        estimator,
        max_its=200,
        delta=1.0e-6,
        prev_estimate=MixtureDistribution(components, weights),
        verbose=False,
    )

    def total(model: Any) -> float:
        return float(np.sum(model.seq_log_density(encode_mixture_data(records, model))))

    return max((random_start, kmeans_start), key=total)


def raw_features(records: Sequence[Tuple[Any, ...]]) -> np.ndarray:
    """Return standardized numbers, one-hot levels and token counts."""
    numeric = np.asarray([[r[0], r[1], r[3]] for r in records], dtype=float)
    numeric = (numeric - numeric.mean(axis=0)) / numeric.std(axis=0)
    levels = np.zeros((len(records), len(LEVELS)))
    tokens = np.zeros((len(records), len(TOKENS)))
    for i, record in enumerate(records):
        levels[i, LEVELS.index(record[2])] = 1.0
        for token in record[4]:
            tokens[i, TOKENS.index(token)] += 1.0
    return np.hstack([numeric, levels, tokens])


def embed(
    records: Sequence[Any], model: Any, seed: int
) -> Tuple[Dict[str, np.ndarray], Any]:
    """Embed the records three ways; the mixture is shared, never refit.

    Returns:
        2-D coordinates by method and the Fisher embedding.
    """
    umap_kwargs = {**UMAP_KWARGS, "random_state": seed}
    posterior, *_ = humap(
        records, mix_model=model, umap_kwargs=dict(umap_kwargs), verbose=False
    )
    fisher, _, _, _, embedding = humap(
        records,
        mix_model=model,
        umap_kwargs=dict(umap_kwargs),
        verbose=False,
        representation="fisher",
        return_embedding=True,
    )
    umap_cls = require_optional("umap", "optional", "fisher_humap_hidden_subgroups")
    raw = umap_cls.UMAP(**umap_kwargs).fit_transform(raw_features(records))
    coords = {
        "posterior": np.asarray(posterior),
        "fisher": np.asarray(fisher),
        "raw": np.asarray(raw),
    }
    return coords, embedding


def knn_agreement(coords: np.ndarray, labels: np.ndarray, k: int = 15) -> float:
    """Return the mean fraction of each point's ``k`` neighbours in its group."""
    index = NearestNeighbors(n_neighbors=k + 1).fit(coords)
    neighbours = index.kneighbors(coords, return_distance=False)[:, 1:]
    return float(np.mean(labels[neighbours] == labels[:, None]))


def cluster_ari(coords: np.ndarray, labels: np.ndarray, seed: int) -> float:
    """Return the ARI of k-means on the coordinates against ``labels``."""
    count = len(np.unique(labels))
    found = KMeans(n_clusters=count, n_init=10, random_state=seed).fit_predict(coords)
    return float(adjusted_rand_score(labels, found))


def pair_separation(coords: np.ndarray, groups: np.ndarray) -> float:
    """Return the mean centroid gap of sibling subgroups over their spread.

    For each super-cluster, the distance between its two subgroup centroids
    is divided by the root-mean-square distance of its points to their own
    subgroup centroid. Values well above 1 mean the pair is drawn apart.
    """
    ratios = []
    for s in range(len(SUPER_CENTERS)):
        parts = [coords[groups == 2 * s + h] for h in (0, 1)]
        centers = [part.mean(axis=0) for part in parts]
        spread = np.sqrt(
            np.mean(
                np.concatenate(
                    [((part - c) ** 2).sum(axis=1) for part, c in zip(parts, centers)]
                )
            )
        )
        ratios.append(float(np.linalg.norm(centers[0] - centers[1]) / spread))
    return float(np.mean(ratios))


def field_attribution(
    embedding: Any, groups: np.ndarray, fitted: np.ndarray
) -> Dict[str, float]:
    """Return each field's share of the sibling-subgroup centroid gap.

    For every fitted component, the squared gap between the Fisher-feature
    centroids of the two largest true subgroups it holds is split into the
    columns of each field, and the shares are averaged over components.
    """
    matrix = embedding.matrix.tocsr()
    shares: Dict[str, List[float]] = {}
    for index, columns in embedding.component_slices.items():
        rows = np.flatnonzero(fitted == index)
        present, counts = np.unique(groups[rows], return_counts=True)
        if len(present) < 2:
            continue
        top = present[np.argsort(-counts)[:2]]
        block = matrix[:, columns]
        gap = np.asarray(
            block[rows[groups[rows] == top[0]]].mean(axis=0)
            - block[rows[groups[rows] == top[1]]].mean(axis=0)
        ).ravel()
        total = float((gap**2).sum())
        fields = embedding.field_slices.get(index, {})
        if total <= 0.0 or not fields:
            continue
        for name, field in fields.items():
            # Field slices are absolute columns; shift them into the block.
            local = slice(field.start - columns.start, field.stop - columns.start)
            label = _field_label(name)
            shares.setdefault(label, []).append(float((gap[local] ** 2).sum()) / total)
    merged: Dict[str, float] = {}
    for name, values in shares.items():
        merged[name] = merged.get(name, 0.0) + float(np.mean(values))
    return merged


def _field_label(name: str) -> str:
    """Map a composite field key such as ``field_4.length`` to its field name."""
    head = name.split(".")[0].removeprefix("field_")
    return FIELDS[int(head)] if head.isdigit() and int(head) < len(FIELDS) else name


def evaluate(
    coords: Dict[str, np.ndarray], groups: np.ndarray, supers: np.ndarray, seed: int
) -> Dict[str, Dict[str, float]]:
    """Return the metrics of every method."""
    return {
        method: {
            "sub kNN": knn_agreement(points, groups),
            "sub ARI": cluster_ari(points, groups, seed),
            "pair sep": pair_separation(points, groups),
            "super kNN": knn_agreement(points, supers),
        }
        for method, points in coords.items()
    }


def plot(
    path: str,
    headline: Dict[str, np.ndarray],
    groups: np.ndarray,
    sweep: Dict[int, List[Dict[str, Dict[str, float]]]],
    headline_k: int,
) -> None:
    """Write the headline grid and the K sweep to ``path``."""
    plt = require_optional("matplotlib.pyplot", "viz", "fisher_humap_hidden_subgroups")
    palette = ["#2a78d6", "#8fbcef", "#eb6834", "#f5b393", "#1baf7a", "#8edcbf"]
    super_palette = ["#2a78d6", "#eb6834", "#1baf7a"]
    figure = plt.figure(figsize=(15, 9.5))
    grid = figure.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.15])
    titles = {
        "posterior": "Posterior humap",
        "fisher": "Fisher humap",
        "raw": "UMAP on raw features",
    }
    for column, method in enumerate(METHODS):
        points = headline[method]
        for row, (labels, colors, what) in enumerate(
            (
                (groups // 2, super_palette, "super-cluster"),
                (groups, palette, "hidden subgroup"),
            )
        ):
            axis = figure.add_subplot(grid[row, column])
            axis.scatter(
                points[:, 0],
                points[:, 1],
                c=[colors[label] for label in labels],
                s=4,
                linewidths=0,
            )
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(f"{titles[method]}\ncolored by {what}", fontsize=10)
    figure.text(
        0.01,
        0.99,
        f"Mixture fitted with K={headline_k} (truth: 3 super-clusters x 2 "
        "hidden subgroups). Light and dark shades of a color are sibling "
        "subgroups.",
        va="top",
        fontsize=10,
    )

    ks = sorted(sweep)
    for row, metric in enumerate(("sub ARI", "sub kNN")):
        axis = figure.add_subplot(grid[row, 3])
        for method, color in zip(METHODS, ("#52514e", "#2a78d6", "#eda100")):
            values = np.array(
                [[run[method][metric] for run in sweep[k]] for k in ks], dtype=float
            )
            axis.errorbar(
                ks,
                values.mean(axis=1),
                yerr=values.std(axis=1),
                label=titles[method],
                color=color,
                marker="o",
                capsize=3,
            )
        axis.axvline(6, color="#8a8984", linestyle=":", linewidth=1)
        axis.set_xlabel("mixture components K (truth = 6)")
        axis.set_ylabel(f"hidden-subgroup {metric.split()[1]}")
        axis.set_xticks(ks)
        axis.grid(alpha=0.3)
        if row == 0:
            axis.legend(fontsize=8, loc="lower right")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(path, dpi=130)


def _parse_args() -> argparse.Namespace:
    """Return the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=3000, help="records per seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4, 6, 8])
    parser.add_argument("--headline-k", type=int, default=3)
    parser.add_argument("--output", default=OUTPUT)
    return parser.parse_args()


def main() -> None:
    """Run the K sweep, print the tables and write the figure."""
    args = _parse_args()
    ks = sorted(set(args.ks) | {args.headline_k})
    sweep: Dict[int, List[Dict[str, Dict[str, float]]]] = {k: [] for k in ks}
    headline: Dict[str, np.ndarray] = {}
    headline_groups = np.zeros(0, dtype=int)
    attribution: Dict[str, float] = {}

    for seed in args.seeds:
        records, groups, supers = sample_records(args.n, seed)
        for k in ks:
            start = time.perf_counter()
            model = fit_mixture(records, k, seed)
            encoded = encode_mixture_data(records, model)
            fitted = np.argmax(np.asarray(model.seq_posterior(encoded)), axis=1)
            coords, embedding = embed(records, model, seed)
            metrics = evaluate(coords, groups, supers, seed)
            sweep[k].append(metrics)
            fit_super = adjusted_rand_score(supers, fitted)
            fit_sub = adjusted_rand_score(groups, fitted)
            print(
                f"seed {seed} K={k}: fitted-label ARI vs super {fit_super:.2f}, "
                f"vs subgroups {fit_sub:.2f} ({time.perf_counter() - start:.0f} s)"
            )
            if k == args.headline_k and seed == args.seeds[0]:
                headline, headline_groups = coords, groups
                attribution = field_attribution(embedding, groups, fitted)

    metric_names = list(next(iter(sweep[ks[0]]))["posterior"])
    print(f"\nMean over seeds {args.seeds} (N={args.n}); higher is better.")
    print(f"{'K':>3s} {'method':10s} " + " ".join(f"{m:>10s}" for m in metric_names))
    for k in ks:
        for method in METHODS:
            means = [
                np.mean([run[method][m] for run in sweep[k]]) for m in metric_names
            ]
            print(f"{k:3d} {method:10s} " + " ".join(f"{v:10.3f}" for v in means))

    if attribution:
        print(
            f"\nWhich fields separate sibling subgroups in the Fisher features "
            f"(K={args.headline_k}, seed {args.seeds[0]}):"
        )
        for name, share in sorted(attribution.items(), key=lambda item: -item[1]):
            print(f"  {name:8s} {share:6.1%}")

    plot(args.output, headline, headline_groups, sweep, args.headline_k)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
