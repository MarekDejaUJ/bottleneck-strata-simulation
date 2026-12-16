"""Strata from fitted distributions of the arm-augmented outcome.

A relevance model estimates the distribution of the arm-augmented outcome given the
covariates, and a clustering rule turns the fitted distributions into strata. The module
holds a relevance model for any probabilistic classifier, one encoder for the clustering
rules (information bottleneck, k-means in three geometries, pairs of terms with hard and
soft assignment) and a rule that chooses the number of strata inside the fitting sample.

The clustering rules are the partitioning algorithms of three impurities of a stratum
(Chou, 1991): the entropy of the arm-augmented outcome for the bottleneck, the Gini index
for k-means, and the width of the bounds for the pairs of terms.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from . import ib
from .bounds.arms import arm_index
from .selection import _arm_mean, _unit_weights, stratum_scores
from .stratify import (
    Design,
    LogisticRelevance,
    _fold_labels,
    _lloyd,
    _nearest,
    best_term_pairs,
    pair_widths,
    pns_terms,
)

RULES = ("bottleneck", "kmeans", "kmeans-arm", "kmeans-root", "kmeans-terms", "term-pairs",
         "term-pairs-soft")


@dataclass
class ClassifierRelevance:
    """Relevance model from any probabilistic classifier.

    ``make`` returns a new classifier with ``fit(features, labels)``, ``predict_proba``
    and ``classes_``. Within every design arm a classifier predicts the observed cell from
    the covariates, the outcome in a forced-treatment arm and the pair of chosen
    treatment and outcome in the free-choice arm, and the arms are assembled with the
    design probabilities. An arm in which one cell holds all persons receives the
    constant distribution; ``floor`` keeps every fitted probability positive.

    ``feature_columns`` lists the features the classifiers read, all features by default.
    """

    make: Callable[[], object]
    feature_columns: np.ndarray | None = None
    floor: float = 1e-6
    _models: list = field(default_factory=list)
    _shape: tuple[int, int] = (2, 2)
    _pi: np.ndarray | None = None

    def _features(self, data: Design) -> np.ndarray:
        f = data.features
        return f if self.feature_columns is None else f[:, self.feature_columns]

    def fit(self, data: Design) -> ClassifierRelevance:
        """Fit one classifier per design arm on the persons of ``data`` and store the
        allocation probabilities of the design; an arm without units raises
        ``ValueError``."""
        feats = self._features(data)
        m, n_y = data.m, data.n_y
        models = []
        for s in range(m + 1):
            sel = data.arm == s
            if not sel.any():
                raise ValueError("a design arm has no units")
            target = data.y[sel] if s < m else data.x[sel] * n_y + data.y[sel]
            n_classes = n_y if s < m else m * n_y
            present = np.unique(target)
            if present.size == 1:
                const = np.zeros(n_classes)
                const[present[0]] = 1.0
                models.append((None, const))
                continue
            clf = self.make()
            clf.fit(feats[sel], target)
            models.append((clf, n_classes))
        self._models, self._shape, self._pi = models, (m, n_y), data.pi
        return self

    def predict(self, data: Design) -> np.ndarray:
        """Fitted distributions of the arm-augmented outcome, one row per person, in the
        layout of :mod:`ibstrata.bounds.arms`.

        ``data`` holds the persons to predict; the model reads the features.
        """
        feats = self._features(data)
        blocks = []
        for s, (clf, info) in enumerate(self._models):
            if clf is None:
                proba = np.tile(info, (feats.shape[0], 1))
            else:
                proba = np.zeros((feats.shape[0], info))
                proba[:, np.asarray(clf.classes_, dtype=int)] = clf.predict_proba(feats)
            proba = np.clip(proba, self.floor, None)
            blocks.append(self._pi[s] * proba / proba.sum(axis=1, keepdims=True))
        q = np.concatenate(blocks, axis=1)
        return q / q.sum(axis=1, keepdims=True)


@dataclass
class DistributionEncoder:
    """Strata from a clustering of fitted distributions of the arm-augmented outcome.

    ``rule`` names the clustering rule:

    - ``"bottleneck"``: information bottleneck by deterministic annealing, the solution
      with at most ``k`` strata at the end of the schedule; a new person is assigned by
      the stationary equation at the fitted distribution of the person;
    - ``"kmeans"``: squared Euclidean distance between fitted distributions;
    - ``"kmeans-arm"``: the same distance between arm-conditional distributions, every
      design arm normalized to one;
    - ``"kmeans-root"``: the same distance between square roots of the fitted
      distributions (Hellinger geometry);
    - ``"kmeans-terms"``: the same distance between the values of the four lower and the
      four upper terms of the PNS bounds at the fitted distributions;
    - ``"term-pairs"``: the ``k`` pairs of a lower and an upper term of the PNS bounds
      with the smallest mean width of the narrowest chosen pair; a person joins the
      narrowest chosen pair at the fitted distribution of the person;
    - ``"term-pairs-soft"``: the same pairs with memberships proportional to
      ``exp(-sharpness * (width of the pair - smallest width))``.

    ``make_model`` returns a new relevance model with ``fit(data)`` and ``predict(data)``;
    the default is the logistic relevance model. ``k = 1`` gives one stratum. With
    ``max_fit`` the annealing of the bottleneck runs on a random subset of at most
    ``max_fit`` fitted distributions, and every person is assigned by the stationary
    equation; the relevance model is always fitted on all persons.

    ``betas`` is the annealing schedule of the bottleneck, ``starts`` the number of random
    starts of the k-means rules, and ``seed`` the seed of the annealing, of the starts and
    of the subset drawn with ``max_fit``.
    """

    k: int = 3
    rule: str = "bottleneck"
    make_model: Callable[[], object] | None = None
    betas: Sequence[float] = tuple(np.geomspace(0.5, 3000, 50))
    starts: int = 10
    seed: int = 0
    sharpness: float = 60.0
    max_fit: int | None = None
    _model: object | None = None
    _sol: ib.IBSolution | None = None
    _centers: np.ndarray | None = None
    _pairs: np.ndarray | None = None
    _pi: np.ndarray | None = None

    def _transform(self, q: np.ndarray) -> np.ndarray:
        if self.rule == "kmeans-arm":
            return q / self._pi[arm_index(2, 2)][None, :]
        if self.rule == "kmeans-root":
            return np.sqrt(q)
        if self.rule == "kmeans-terms":
            a_lo, a_hi = pns_terms()
            p = q / self._pi[arm_index(2, 2)][None, :]
            return np.concatenate([p @ a_lo.T, p @ a_hi.T], axis=1)
        return q

    def fit(self, data: Design, model: object | None = None) -> DistributionEncoder:
        """Fit the relevance model and the clustering; ``model`` passes a relevance model
        that is already fitted on ``data``."""
        if self.rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        if model is None:
            model = (LogisticRelevance(1.0) if self.make_model is None else self.make_model())
            model.fit(data)
        self._model, self._pi = model, np.asarray(data.pi, dtype=float)
        if self.k <= 1:
            return self
        q = model.predict(data)
        if self.rule == "bottleneck":
            if self.max_fit is not None and q.shape[0] > self.max_fit:
                rows = np.random.default_rng(self.seed).choice(q.shape[0], self.max_fit,
                                                               replace=False)
                q = q[np.sort(rows)]
            path = ib.anneal(np.full(q.shape[0], 1.0 / q.shape[0]), q, np.asarray(self.betas),
                             k_max=self.k, seed=self.seed)
            for sol in path.solutions:
                if sol.k <= self.k:
                    self._sol = sol
        elif self.rule.startswith("kmeans"):
            self._centers = _lloyd(self._transform(q), self.k, self.starts,
                                   np.random.default_rng(self.seed))
        else:
            if data.m != 2 or data.n_y != 2:
                raise ValueError("pairs of terms need a binary treatment and outcome")
            self._pairs, _ = best_term_pairs(pair_widths(q, data.pi), self.k)
        return self

    def memberships(self, data: Design) -> np.ndarray:
        """Memberships of the persons of ``data`` under the fitted rule, one row per
        person: soft for the rules ``"bottleneck"`` and ``"term-pairs-soft"``, one-hot
        for the other rules, and one column of ones for ``k = 1``."""
        if self.k <= 1:
            return np.ones((data.n, 1))
        q = self._model.predict(data)
        if self.rule == "bottleneck":
            g = ib.encode(self._sol, q)
            return g[:, self._sol.p_t > 1e-12]
        if self.rule.startswith("kmeans"):
            return _nearest(self._transform(q), self._centers)
        w = pair_widths(q, self._pi)[:, self._pairs]
        if self.rule == "term-pairs":
            return np.eye(self._pairs.size)[w.argmin(axis=1)]
        s = np.exp(-self.sharpness * (w - w.min(axis=1, keepdims=True)))
        return s / s.sum(axis=1, keepdims=True)


@dataclass
class ProductEncoder:
    """Strata formed by the combinations of the strata of several encoders, for example
    one encoder per group of covariates. The memberships of a combination are the
    products of the memberships of its parts."""

    encoders: Sequence[object]

    def fit(self, data: Design) -> ProductEncoder:
        """Fit every encoder of ``encoders`` on the persons of ``data``."""
        for enc in self.encoders:
            enc.fit(data)
        return self

    def memberships(self, data: Design) -> np.ndarray:
        """Memberships of the persons of ``data`` in the combinations of strata: the
        products of the memberships of the parts, the first part varying slowest."""
        g = np.ones((data.n, 1))
        for enc in self.encoders:
            part = np.asarray(enc.memberships(data), dtype=float)
            g = (g[:, :, None] * part[:, None, :]).reshape(data.n, -1)
        return g


def strata_gains(data: Design, make_encoder: Callable[[int], object],
                 k_values: Sequence[int] = (2, 3, 4, 5), seed: int = 0,
                 shrink: float = 20.0, weights: np.ndarray | None = None
                 ) -> dict[int, tuple[float, float]]:
    """Gain in the width of the bounds of ``k`` strata against one stratum, measured
    inside ``data`` on an inner split.

    The persons are split into two halves within the design arms. For every ``k`` an
    encoder from ``make_encoder(k)`` is fitted on the first half, the binding terms of its
    strata are selected on the first half, and the width of the selected terms is
    evaluated on the second half, where one pair of terms selected on the first half
    serves as the reference. The gain is the mean paired difference of the two widths,
    as a sum over the design arms, and comes with its standard error.

    ``k_values`` lists the numbers of strata to measure and ``seed`` seeds the inner
    split. ``shrink`` is the weight, in persons per design arm, of the pooled proportions
    in the selection of the terms. ``weights`` holds the inverse probabilities of the
    design arm of every person given the covariates, for designs whose arm probabilities
    depend on covariates. The result maps every number to the gain and the standard
    error.
    """
    inner = _fold_labels(data, 2, np.random.default_rng(seed))
    fit_rows = np.flatnonzero(inner == 0)
    val_rows = np.flatnonzero(inner == 1)
    fit_part = data.subset(fit_rows)
    w = _unit_weights(data, weights)

    def width_scores(g: np.ndarray) -> np.ndarray:
        train = [g, g]
        h_lo, h_hi = stratum_scores(data, g, 1 - inner, train, shrink, weights)
        return h_hi - h_lo

    base = width_scores(np.ones((data.n, 1)))
    out = {}
    for k in k_values:
        enc = make_encoder(int(k)).fit(fit_part)
        g = np.asarray(enc.memberships(data), dtype=float)
        diff = base - width_scores(g)
        value, influence = _arm_mean(data, diff, w, val_rows)
        out[int(k)] = (float(value), float(np.sqrt((influence ** 2).sum()) / val_rows.size))
    return out


def choose_strata(gains: dict[int, tuple[float, float]], threshold: float = 0.0) -> int:
    """Number of strata from the gains of :func:`strata_gains`: one stratum when the
    largest gain is at most ``threshold`` standard errors (and when no gain is positive),
    otherwise the smallest number whose gain lies within one standard error of the
    largest gain."""
    best = max(gains, key=lambda k: gains[k][0])
    gain, se = gains[best]
    if gain <= 0.0 or gain <= threshold * se:
        return 1
    for k in sorted(gains):
        if gains[k][0] >= gain - se:
            return k
    return best


@dataclass
class AutoStrataEncoder:
    """Encoder whose number of strata is chosen inside the fitting sample.

    ``make_encoder(k)`` returns a new encoder with ``k`` strata. ``fit`` measures the gains
    of the numbers in ``k_values`` with :func:`strata_gains`, chooses the number with
    :func:`choose_strata` and fits the encoder of the chosen number on all fitting
    persons. The choice reads the fitting persons only, so a cross-fitted encoder of this
    class is a stratifier fitted out of fold like any other.

    ``threshold`` passes to :func:`choose_strata`; ``seed`` and ``shrink`` pass to
    :func:`strata_gains`. ``k_`` and ``gains_`` record the chosen number and the gains.
    """

    make_encoder: Callable[[int], object]
    k_values: Sequence[int] = (2, 3, 4, 5)
    threshold: float = 0.0
    seed: int = 0
    shrink: float = 20.0
    k_: int = 1
    gains_: dict = field(default_factory=dict)
    _enc: object | None = None

    def fit(self, data: Design) -> AutoStrataEncoder:
        """Measure the gains on the persons of ``data``, choose the number of strata and
        fit the encoder of the chosen number; one stratum needs no encoder."""
        self.gains_ = strata_gains(data, self.make_encoder, self.k_values, self.seed,
                                   self.shrink)
        self.k_ = choose_strata(self.gains_, self.threshold)
        self._enc = self.make_encoder(self.k_).fit(data) if self.k_ > 1 else None
        return self

    def memberships(self, data: Design) -> np.ndarray:
        """Memberships of the persons of ``data`` under the chosen encoder; one column
        of ones when one stratum was chosen."""
        if self._enc is None:
            return np.ones((data.n, 1))
        return np.asarray(self._enc.memberships(data), dtype=float)


__all__ = [
    "RULES",
    "AutoStrataEncoder",
    "ClassifierRelevance",
    "DistributionEncoder",
    "ProductEncoder",
    "choose_strata",
    "strata_gains",
]
