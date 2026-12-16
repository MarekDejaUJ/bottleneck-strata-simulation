"""Relevance model with latent classes.

The arm-augmented outcome depends on the covariates through ``k`` latent classes. The
class of a person follows a multinomial logistic regression on the covariates, and every
class has one distribution of the observed cell within every design arm. All design arms
enter one likelihood, so the class regression is fitted on all persons. The fitted
distribution of a person is the mixture of the class distributions with the class
probabilities of the person, a point of the simplex spanned by ``k`` distributions.

The classes serve as strata (:meth:`LatentClassRelevance.memberships`), and the fitted
distributions serve every rule that reads fitted distributions, such as
:func:`ibstrata.selection.unit_term_bounds` and
:class:`ibstrata.strata.DistributionEncoder`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .bounds.arms import arm_index
from .strata import DistributionEncoder
from .stratify import Design, LogisticRelevance


def _log_sum_exp(values: np.ndarray) -> np.ndarray:
    """Logarithm of the sum of exponentials of every row, as a column."""
    top = values.max(axis=1, keepdims=True)
    return top + np.log(np.exp(values - top).sum(axis=1, keepdims=True))


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    return logits - _log_sum_exp(logits)


@dataclass
class LatentClassRelevance:
    """Latent-class model of the arm-augmented outcome, fitted by EM.

    ``P(t | c)`` is a multinomial logistic regression on the standardized features with
    the penalty of ``penalty / 2`` times the squared norm of the coefficients. ``P(x, y |
    t, s)`` is one distribution for every class ``t`` and design arm ``s``, estimated with
    ``pseudo`` observations at the pooled proportions of the arm, which keep every
    probability positive. EM starts from memberships of the persons, by default the
    k-means clusters of the fitted distributions of the logistic relevance model with the
    same penalty, and stops when no class probability of a person changes by more than
    ``tol`` or after ``max_iter`` iterations. Every iteration raises the penalized
    likelihood, recorded in ``history_``.

    ``seed`` seeds the k-means start and ``feature_columns`` lists the features the model
    reads, all features by default. After ``fit``, ``coef_`` and ``intercept_`` hold the
    class regression and ``cells_`` the distribution of the observed cell of every class,
    every design arm summing to one.
    """

    k: int = 3
    penalty: float = 1.0
    pseudo: float = 1.0
    max_iter: int = 60
    tol: float = 1e-3
    seed: int = 0
    feature_columns: np.ndarray | None = None
    coef_: np.ndarray | None = None
    intercept_: np.ndarray | None = None
    cells_: np.ndarray | None = None
    history_: list[float] = field(default_factory=list)
    _center: np.ndarray | None = None
    _scale: np.ndarray | None = None
    _shape: tuple[int, int] = (2, 2)
    _pi: np.ndarray | None = None

    def _features(self, data: Design) -> np.ndarray:
        f = data.features
        return f if self.feature_columns is None else f[:, self.feature_columns]

    def _z(self, data: Design) -> np.ndarray:
        return (self._features(data) - self._center) / self._scale

    def default_start(self, data: Design) -> np.ndarray:
        """Memberships of the k-means clusters of the fitted distributions of the logistic
        relevance model with the penalty of the model.

        ``data`` holds the fitting persons.
        """
        logistic = LogisticRelevance(self.penalty, self.feature_columns).fit(data)
        encoder = DistributionEncoder(k=self.k, rule="kmeans", seed=self.seed)
        return np.asarray(encoder.fit(data, model=logistic).memberships(data), dtype=float)

    def fit(self, data: Design, start: np.ndarray | None = None) -> LatentClassRelevance:
        """Fit the model. ``start`` holds memberships of the persons in at most ``k``
        classes, one row per person.

        ``data`` holds the fitting persons. An arm with the allocation probability zero
        (a two-arm design without the free-choice arm) keeps uniform class distributions,
        which the fitted distributions weight by zero; any other arm without units raises
        ``ValueError``.
        """
        if self.k < 1:
            raise ValueError("the number of classes is at least one")
        feats = self._features(data)
        self._center = feats.mean(axis=0)
        scale = feats.std(axis=0)
        self._scale = np.where(scale > 1e-12, scale, 1.0)
        z = self._z(data)
        n, d = z.shape
        k = self.k
        m, n_y = data.m, data.n_y
        arm_of_cell = arm_index(m, n_y)
        cells = data.cell()
        hot = np.eye(arm_of_cell.size)[cells]
        arm_hot = np.eye(m + 1)[arm_of_cell]
        totals = hot.sum(axis=0) @ arm_hot
        empty = totals == 0
        if (empty & (np.asarray(data.pi, dtype=float) > 0)).any():
            raise ValueError("a design arm has no units")
        pooled = hot.sum(axis=0) / np.where(empty, 1.0, totals)[arm_of_cell]
        pooled = np.where(empty[arm_of_cell], 1.0 / np.bincount(arm_of_cell)[arm_of_cell],
                          pooled)
        observed = ~empty[arm_of_cell]
        if start is None:
            start = self.default_start(data) if k > 1 else np.ones((n, 1))
        start = np.asarray(start, dtype=float)
        if start.shape[0] != n or start.shape[1] > k:
            raise ValueError("start needs one row per person and at most k columns")
        resp = np.zeros((n, k))
        resp[:, :start.shape[1]] = start
        resp = 0.9 * resp + 0.1 / k
        resp /= resp.sum(axis=1, keepdims=True)
        theta = np.zeros(k * (d + 1))

        def unpack(th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return th[:k * d].reshape(k, d), th[k * d:]

        def gate_loss(th: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray]:
            coef, icpt = unpack(th)
            log_g = _log_softmax(z @ coef.T + icpt)
            loss = -(target * log_g).sum() + 0.5 * self.penalty * (coef ** 2).sum()
            diff = np.exp(log_g) - target
            grad = np.concatenate([(diff.T @ z + self.penalty * coef).ravel(), diff.sum(axis=0)])
            return float(loss), grad

        def class_cells(target: np.ndarray) -> np.ndarray:
            counts = target.T @ hot + self.pseudo * pooled[None, :]
            return counts / (counts @ arm_hot)[:, arm_of_cell]

        def objective(th: np.ndarray, p: np.ndarray) -> float:
            coef, icpt = unpack(th)
            log_joint = _log_softmax(z @ coef.T + icpt) + np.log(p[:, cells].T)
            prior = 0.0
            if self.pseudo > 0:
                seen = (pooled > 0) & observed
                prior = self.pseudo * float((pooled[seen][None, :] * np.log(p[:, seen])).sum())
            return float(_log_sum_exp(log_joint).sum() + prior
                         - 0.5 * self.penalty * (coef ** 2).sum())

        self.history_ = []
        for _ in range(self.max_iter):
            p = class_cells(resp)
            theta = minimize(gate_loss, theta, args=(resp,), jac=True, method="L-BFGS-B",
                             options={"maxiter": 25}).x
            self.history_.append(objective(theta, p))
            coef, icpt = unpack(theta)
            log_joint = _log_softmax(z @ coef.T + icpt) + np.log(p[:, cells].T)
            new = np.exp(log_joint - _log_sum_exp(log_joint))
            change = float(np.abs(new - resp).max())
            resp = new
            if change < self.tol:
                break
        self.cells_ = class_cells(resp)
        theta = minimize(gate_loss, theta, args=(resp,), jac=True, method="L-BFGS-B",
                         options={"maxiter": 200}).x
        self.history_.append(objective(theta, self.cells_))
        self.coef_, self.intercept_ = unpack(theta)
        self._shape, self._pi = (m, n_y), np.asarray(data.pi, dtype=float)
        return self

    def class_probabilities(self, data: Design) -> np.ndarray:
        """``P(t | c)``, one row per person.

        ``data`` holds the persons to predict.
        """
        return np.exp(_log_softmax(self._z(data) @ self.coef_.T + self.intercept_))

    def predict(self, data: Design) -> np.ndarray:
        """Fitted distributions of the arm-augmented outcome, one row per person, in the
        layout of :mod:`ibstrata.bounds.arms`.

        ``data`` holds the persons to predict; the model reads the features.
        """
        m, n_y = self._shape
        weights = self._pi[arm_index(m, n_y)]
        q = self.class_probabilities(data) @ (self.cells_ * weights[None, :])
        q = np.clip(q, 1e-12, None)
        return q / q.sum(axis=1, keepdims=True)

    def memberships(self, data: Design) -> np.ndarray:
        """Hard classes: one for the class with the largest probability of the person.

        ``data`` holds the persons to assign.
        """
        return np.eye(self.k)[self.class_probabilities(data).argmax(axis=1)]

    def log_probability(self, data: Design) -> float:
        """Mean log probability of the observed cell given the design arm and the
        covariates, the predictive fit of the model on ``data``."""
        m, n_y = self._shape
        q = self.predict(data)[np.arange(data.n), data.cell()]
        return float(np.log(q / self._pi[data.arm]).mean())


__all__ = ["LatentClassRelevance"]
