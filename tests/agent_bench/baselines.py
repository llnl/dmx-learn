"""External baselines for the synthetic suite: one-hot GMMs and StepMix (#238).

Each baseline is a method ``(Case, seed) -> MethodResult`` like
:func:`tests.agent_bench.runner.dpm_baseline`. They live here, not in
``src/dmx``, because one-hot encoding is allowed only as the baseline under test
(golden rule 2). ``sklearn`` and ``stepmix`` are benchmark-only dependencies
(``_benchmarks/requirements-baselines.txt``) and are imported inside the
functions.

**Held-out log-likelihood for the sklearn rows.** A Gaussian mixture is a density
on the standardized matrix ``z = (x - mean) / std``. Two corrections bring it back
to the records' own scale:

* *Change of variables.* ``log p(x) = log q(z) - sum_j log std_j``.
* *Dequantization.* Counts and one-hot columns are discrete, so a density on them
  is not a probability. Each discrete column gets uniform noise ``U[0, 1)`` (seeded,
  the same noise every time the same records are encoded) before standardizing.
  Then ``log P(x) >= E_u log q(x + u)`` (Jensen, disjoint unit cells), so the
  reported held-out value is an unbiased estimate of a *lower bound* on the
  log-likelihood of the discrete model. The noise also stops a component from
  collapsing onto a constant dummy column, which would inflate the density.

String fields become one-hot dummies with the last level (in sorted order) as the
reference, so the columns are not collinear. Continuous and positive fields enter
as given (no log transform), and counts enter as numeric columns.

**StepMix** uses its own measurement models: ``gaussian_full`` over all continuous
fields and ``categorical`` over strings and counts (StepMix has no Poisson). Its
``score`` is a proper log-likelihood on the original scale, so it needs no
correction. It has no per-row score, so the per-row log-density is the average.

**Component count.** ``onehot_gmm`` and ``stepmix`` take the K in 1..``MAX_K`` with
the lowest BIC. ``onehot_bgmm`` uses a Dirichlet-process prior with ``MAX_K``
components and counts those with weight above ``BGMM_MIN_WEIGHT``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tests.agent_bench.generators import Case
from tests.agent_bench.runner import Method, MethodResult

__all__ = [
    "MAX_K",
    "BGMM_MIN_WEIGHT",
    "INSTALL_HINT",
    "OneHotDesign",
    "onehot_gmm",
    "onehot_bgmm",
    "stepmix_baseline",
    "external_methods",
]

#: Largest K tried (the same cap as ``DPM_MAX_COMP`` in the runner).
MAX_K = 10
#: A Bayesian mixture component counts toward K above this weight.
BGMM_MIN_WEIGHT = 0.01
#: Cap on EM iterations for every baseline (kept small, to stay fast).
MAX_ITER = 300
INSTALL_HINT = "pip install -r _benchmarks/requirements-baselines.txt"

Records = Sequence[Any]


def _kind(values: Sequence[Any]) -> str:
    """Return ``categorical``, ``count`` or ``continuous`` for one field."""
    if all(isinstance(v, str) for v in values):
        return "categorical"
    if all(
        isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in values
    ):
        return "count"
    if all(isinstance(v, (float, int, np.floating, np.integer)) for v in values):
        return "continuous"
    raise ValueError("Baselines support string, integer and float fields only.")


class OneHotDesign:
    """Standardized one-hot design matrix fitted on training records.

    Args:
        train: Training records (tuples with one value per field).
        seed: Seed of the dequantization noise.

    Attributes:
        kinds: Field kind per field.
        levels: Sorted levels of each string field (``None`` for other fields).
        n_discrete: Number of discrete (count and dummy) columns.
        log_jacobian: ``-sum log std`` over the kept columns, the
            change-of-variables term added to a density on the standardized scale.
    """

    def __init__(self, train: Records, seed: int) -> None:
        self.seed = int(seed)
        cols = list(zip(*train))
        self.kinds = [_kind(c) for c in cols]
        self.levels: List[Optional[Tuple[str, ...]]] = [
            tuple(sorted(set(c))) if k == "categorical" else None
            for c, k in zip(cols, self.kinds)
        ]
        raw, self._discrete = self._raw(train)
        noisy = self._dequantize(raw)
        self._mean = noisy.mean(axis=0)
        std = noisy.std(axis=0)
        self._keep = std > 0
        self._std = np.where(self._keep, std, 1.0)
        self.log_jacobian = float(-np.sum(np.log(self._std[self._keep])))
        self.n_discrete = int(np.sum(self._discrete))

    def _raw(self, records: Records) -> Tuple[np.ndarray, np.ndarray]:
        """Return the unstandardized matrix and a mask of its discrete columns."""
        n = len(records)
        blocks: List[np.ndarray] = []
        mask: List[bool] = []
        for j, (kind, levels) in enumerate(zip(self.kinds, self.levels)):
            col = [r[j] for r in records]
            if levels is None:
                blocks.append(np.asarray(col, dtype=float).reshape(n, 1))
                mask.append(kind == "count")
            else:
                for lev in levels[:-1]:
                    blocks.append(np.asarray([v == lev for v in col], float)[:, None])
                    mask.append(True)
        return np.hstack(blocks), np.asarray(mask, dtype=bool)

    def _dequantize(self, raw: np.ndarray) -> np.ndarray:
        """Add ``U[0, 1)`` noise to the discrete columns (same noise per call)."""
        rng = np.random.RandomState(self.seed)
        noise = rng.uniform(size=raw.shape)
        return np.asarray(raw + np.where(self._discrete, noise, 0.0))

    def transform(self, records: Records) -> np.ndarray:
        """Return the standardized, dequantized matrix of ``records``."""
        raw, _ = self._raw(records)
        z = (self._dequantize(raw) - self._mean) / self._std
        return np.asarray(z[:, self._keep])


@dataclass
class _Encoder:
    """Encoder protocol used by :mod:`dmx.utils.scores` (``seq_encode`` only)."""

    encode: Callable[[Records], Any]

    def seq_encode(self, records: Records) -> Any:
        """Return the model's matrix for ``records``."""
        return self.encode(records)


class ExternalModel:
    """Adapter that gives an external fit the ``seq_*`` interface the suite uses.

    Args:
        encode: Map from records to the model's input matrix.
        log_density: Per-row log-density of that matrix on the records' scale.
        posterior: Per-row component probabilities of that matrix.
    """

    def __init__(
        self,
        encode: Callable[[Records], Any],
        log_density: Callable[[Any], np.ndarray],
        posterior: Callable[[Any], np.ndarray],
    ) -> None:
        self._encoder = _Encoder(encode)
        self._log_density = log_density
        self._posterior = posterior

    def dist_to_encoder(self) -> _Encoder:
        """Return the encoder."""
        return self._encoder

    def seq_log_density(self, enc: Any) -> np.ndarray:
        """Return the per-row log-density."""
        return np.asarray(self._log_density(enc), dtype=float)

    def seq_posterior(self, enc: Any) -> np.ndarray:
        """Return the per-row component probabilities."""
        return np.asarray(self._posterior(enc), dtype=float)


def _sklearn() -> Any:
    try:
        from sklearn import mixture  # pylint: disable=import-outside-toplevel
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(f"scikit-learn is needed: {INSTALL_HINT}") from exc
    return mixture


def _gmm_model(design: OneHotDesign, fitted: Any) -> ExternalModel:
    jac = design.log_jacobian
    return ExternalModel(
        design.transform,
        lambda z: fitted.score_samples(z) + jac,
        fitted.predict_proba,
    )


def onehot_gmm(case: Case, seed: int) -> MethodResult:
    """Fit sklearn ``GaussianMixture`` on one-hot data, K by BIC.

    Args:
        case: Benchmark case.
        seed: Seed for the dequantization noise and every fit.

    Returns:
        The adapted model and the BIC-selected number of components.
    """
    mixture = _sklearn()
    design = OneHotDesign(case.train, seed)
    z = design.transform(case.train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = [
            mixture.GaussianMixture(
                k, covariance_type="full", random_state=seed, max_iter=MAX_ITER
            ).fit(z)
            for k in range(1, min(MAX_K, len(z)) + 1)
        ]
    best = min(fits, key=lambda gm: float(gm.bic(z)))
    return MethodResult(_gmm_model(design, best), int(best.n_components))


def onehot_bgmm(case: Case, seed: int) -> MethodResult:
    """Fit sklearn ``BayesianGaussianMixture`` (Dirichlet process) on one-hot data.

    Args:
        case: Benchmark case.
        seed: Seed for the dequantization noise and the fit.

    Returns:
        The adapted model and the number of components with weight above
        :data:`BGMM_MIN_WEIGHT`.
    """
    mixture = _sklearn()
    design = OneHotDesign(case.train, seed)
    z = design.transform(case.train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bg = mixture.BayesianGaussianMixture(
            n_components=min(MAX_K, len(z)),
            weight_concentration_prior_type="dirichlet_process",
            covariance_type="full",
            random_state=seed,
            max_iter=MAX_ITER,
        ).fit(z)
    k = int(np.sum(bg.weights_ > BGMM_MIN_WEIGHT))
    return MethodResult(_gmm_model(design, bg), max(k, 1))


class _StepMixDesign:
    """Continuous columns first, then integer-coded categorical columns."""

    def __init__(self, train: Records) -> None:
        cols = list(zip(*train))
        kinds = [_kind(c) for c in cols]
        self.cont = [j for j, k in enumerate(kinds) if k == "continuous"]
        self.cat = [j for j, k in enumerate(kinds) if k != "continuous"]
        self.codes: Dict[int, Dict[Any, int]] = {
            j: {v: i for i, v in enumerate(sorted(set(cols[j])))} for j in self.cat
        }

    def measurement(self) -> Dict[str, Dict[str, Any]]:
        """Return StepMix's measurement description."""
        out: Dict[str, Dict[str, Any]] = {}
        if self.cont:
            out["continuous"] = {
                "model": "gaussian_full",
                "n_columns": len(self.cont),
            }
        if self.cat:
            out["categorical"] = {"model": "categorical", "n_columns": len(self.cat)}
        return out

    def transform(self, records: Records) -> np.ndarray:
        """Return the matrix StepMix consumes (raises on a level unseen in train)."""
        cont = [[float(r[j]) for j in self.cont] for r in records]
        cat = [[self.codes[j][r[j]] for j in self.cat] for r in records]
        n = len(records)
        return np.hstack(
            [
                np.asarray(cont, dtype=float).reshape(n, len(self.cont)),
                np.asarray(cat, dtype=float).reshape(n, len(self.cat)),
            ]
        )


def stepmix_baseline(case: Case, seed: int) -> MethodResult:
    """Fit a StepMix latent class model, K by BIC.

    Args:
        case: Benchmark case.
        seed: Seed for every fit.

    Returns:
        The adapted model and the BIC-selected number of components.
    """
    try:
        from stepmix.stepmix import StepMix  # pylint: disable=import-outside-toplevel
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(f"stepmix is needed: {INSTALL_HINT}") from exc
    design = _StepMixDesign(case.train)
    x = design.transform(case.train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = [
            StepMix(
                n_components=k,
                measurement=design.measurement(),
                random_state=seed,
                max_iter=MAX_ITER,
                progress_bar=0,
                verbose=0,
            ).fit(x)
            for k in range(1, min(MAX_K, len(x)) + 1)
        ]
    fitted = min(fits, key=lambda sm: float(sm.bic(x)))

    def log_density(x_enc: np.ndarray) -> np.ndarray:
        return np.full(len(x_enc), float(fitted.score(x_enc)))

    model = ExternalModel(design.transform, log_density, fitted.predict_proba)
    return MethodResult(model, int(fitted.n_components))


def external_methods() -> Dict[str, Method]:
    """Return the external baselines by name (kept out of ``METHODS``).

    Returns:
        ``onehot_gmm``, ``onehot_bgmm`` and ``stepmix``.
    """
    return {
        "onehot_gmm": onehot_gmm,
        "onehot_bgmm": onehot_bgmm,
        "stepmix": stepmix_baseline,
    }
