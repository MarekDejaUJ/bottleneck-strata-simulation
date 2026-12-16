"""Bounds with terms selected by a map of the covariates, and estimators without strata.

The Tian-Pearl lower bound on PNS is the largest of four affine terms and the upper bound
the smallest of four affine terms. For every map from the covariates to a lower and an
upper term that is fixed without the persons it is evaluated on, the mean of the selected
lower term lies at or below the lower bound of the full covariates, and the mean of the
selected upper term at or above the upper bound. Because the design arm is independent of
the covariates, each mean is a sum over the design arms of the mean of a bounded score of
the covariates and the observed cell, so the estimates are sums of sample means.

Three maps are covered: one pair of terms for all persons (no covariates), one pair per
stratum selected from the stratum proportions of the other fold, and one pair per person
selected at a fitted distribution of the arm-augmented outcome. The last map carries the
dual bounds of Ji, Lei and Spector (2023) to a design with a free-choice arm: for a binary
outcome the conditional dual is solved by the binding term at the fitted distribution.

The module also holds two estimators for comparison: the average of the bounds evaluated
at fitted distributions, and the interval without strata from the whole sample with a
simultaneous critical value for the terms of each bound.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .bounds.arms import arm_index
from .stratify import (
    Design,
    _fold_labels,
    _shrunk_proportions,
    imbens_manski,
    pns_terms,
)


def _check_binary(data: Design) -> None:
    if data.m != 2 or data.n_y != 2:
        raise ValueError("selected terms need a binary treatment and a binary outcome")


def _check_terms(pi: np.ndarray, arms: str) -> None:
    """A design arm with the allocation probability zero holds no persons. A design
    without the free-choice arm serves the terms of the forced-treatment arms only, and
    the forced-treatment arms need positive probabilities."""
    pi = np.asarray(pi, dtype=float)
    if (pi[:2] <= 0).any():
        raise ValueError("both forced-treatment arms need a positive allocation probability")
    if arms == "all" and pi[2] <= 0:
        raise ValueError("a design without the free-choice arm serves only the terms of the "
                         "forced-treatment arms (arms = 'forced')")


def _arm_conditional(q: np.ndarray, pi: np.ndarray, arms: str) -> np.ndarray:
    """Arm-conditional cell probabilities of distributions of the arm-augmented outcome,
    zero in the cells of a design arm with the allocation probability zero."""
    _check_terms(pi, arms)
    w = np.asarray(pi, dtype=float)[arm_index(2, 2)][None, :]
    q = np.atleast_2d(np.asarray(q, dtype=float))
    return np.divide(q, w, out=np.zeros_like(q), where=w > 0)


def _unit_weights(data: Design, weights: np.ndarray | None) -> np.ndarray:
    """Weights of the persons, scaled to mean one within every design arm."""
    w = np.ones(data.n) if weights is None else np.asarray(weights, dtype=float).copy()
    for s in range(data.m + 1):
        sel = data.arm == s
        if sel.any():
            w[sel] = w[sel] / w[sel].mean()
    return w


def term_scores(data: Design, lower_term: np.ndarray, upper_term: np.ndarray,
                x: int = 1, y: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Scores of the selected terms: for every person the coefficient of the person's
    lower term and of the person's upper term on the arm-conditional probability of the
    observed cell. The sum over the design arms of the mean score is the mean of the
    selected term.

    ``data`` holds the persons of a binary design; ``lower_term`` and ``upper_term`` hold
    the index of the lower and of the upper term of every person (rows of ``pns_terms``);
    ``x`` and ``y`` are the indices of the treatment and of the outcome of interest.
    """
    _check_binary(data)
    a_lo, a_hi = pns_terms(x, y)
    cells = data.cell()
    return a_lo[np.asarray(lower_term), cells], a_hi[np.asarray(upper_term), cells]


def fitted_terms(fitted: np.ndarray, pi: np.ndarray, x: int = 1, y: int = 1,
                 arms: str = "all") -> tuple[np.ndarray, np.ndarray]:
    """Binding lower and upper term at every row of fitted distributions of the
    arm-augmented outcome.

    ``pi`` holds the allocation probabilities of the three design arms; ``x`` and ``y``
    are the indices of the treatment and of the outcome of interest. Among equal values
    the first term is taken. ``arms = "forced"`` restricts the terms to the terms of the two forced-treatment
    arms (:func:`ibstrata.stratify.pns_terms`).
    """
    a_lo, a_hi = pns_terms(x, y, arms)
    p = _arm_conditional(fitted, pi, arms)
    return (p @ a_lo.T).argmax(axis=1), (p @ a_hi.T).argmin(axis=1)


def _arm_sums(coef: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """Sum of ``coef * prob`` over the cells of every design arm, shape (rows, 3)."""
    arm_of_cell = arm_index(2, 2)
    prod = coef * prob
    return np.stack([prod[:, arm_of_cell == s].sum(axis=1) for s in range(3)], axis=1)


def term_fits(fitted: np.ndarray, lower_term: np.ndarray, upper_term: np.ndarray,
              pi: np.ndarray, x: int = 1, y: int = 1, arms: str = "all"
              ) -> tuple[np.ndarray, np.ndarray]:
    """Fitted means of the scores of selected terms: for every person and every design
    arm, the mean score of the lower and of the upper term of the person under the fitted
    distribution of the person in the arm, shape (persons, 3). The fitted means serve as
    the adjustment of :func:`score_bounds`.

    ``fitted`` holds one distribution per person, ``lower_term`` and ``upper_term`` the
    index of the terms of every person, and ``pi`` the allocation probabilities; ``x`` and
    ``y`` are the indices of the treatment and of the outcome of interest; ``arms = "forced"`` restricts the terms to the terms of the two forced-treatment
    arms (:func:`ibstrata.stratify.pns_terms`).
    """
    a_lo, a_hi = pns_terms(x, y, arms)
    p = _arm_conditional(fitted, pi, arms)
    return (_arm_sums(a_lo[np.asarray(lower_term)], p),
            _arm_sums(a_hi[np.asarray(upper_term)], p))


def stratum_scores(data: Design, memberships: np.ndarray, fold_of: np.ndarray,
                   train_memberships: Sequence[np.ndarray] | None = None,
                   shrink: float = 20.0, weights: np.ndarray | None = None,
                   x: int = 1, y: int = 1, fits: bool = False):
    """Scores with one pair of terms per stratum, selected out of fold.

    For every fold, the lower and the upper term that bind at the proportions of a
    stratum among the persons outside the fold are selected, with the proportions shrunk
    toward the pooled proportions of the persons outside the fold by the weight of
    ``shrink`` persons per design arm. A person of the fold receives the scores of the
    terms of the person's stratum, averaged with the memberships when these are soft.
    ``weights`` are inverse probabilities of the design arm of a person given the
    covariates, for designs whose arm probabilities depend on covariates. With
    ``fits = True`` the function also returns, for every person and design arm, the mean
    score of the selected terms at the stratum proportions of the persons outside the
    fold, the adjustment of :func:`score_bounds`.

    ``data`` holds the persons of a binary design, ``memberships`` one row per person and
    ``fold_of`` the fold of every person. ``train_memberships[f]`` holds, in the rows of
    the persons outside fold ``f``, the memberships under the encoder of fold ``f``
    (default: ``memberships``). ``x`` and ``y`` are the indices of the treatment and of
    the outcome of interest.
    """
    _check_binary(data)
    a_lo, a_hi = pns_terms(x, y)
    arm_of_cell = arm_index(2, 2)
    cells = data.cell()
    w = _unit_weights(data, weights)
    onehot = np.eye(8)[cells] * w[:, None]
    g_all = np.asarray(memberships, dtype=float)
    h_lo, h_hi = np.zeros(data.n), np.zeros(data.n)
    m_lo, m_hi = np.zeros((data.n, 3)), np.zeros((data.n, 3))
    for f in np.unique(fold_of):
        test = np.flatnonzero(fold_of == f)
        train = np.flatnonzero(fold_of != f)
        g_train = (g_all if train_memberships is None else train_memberships[f])[train]
        chosen = _shrunk_proportions(g_train, onehot[train], arm_of_cell, shrink)
        sel_lo = (chosen @ a_lo.T).argmax(axis=1)
        sel_hi = (chosen @ a_hi.T).argmin(axis=1)
        g_test = g_all[test]
        h_lo[test] = (g_test * a_lo[sel_lo][:, cells[test]].T).sum(axis=1)
        h_hi[test] = (g_test * a_hi[sel_hi][:, cells[test]].T).sum(axis=1)
        m_lo[test] = g_test @ _arm_sums(a_lo[sel_lo], chosen)
        m_hi[test] = g_test @ _arm_sums(a_hi[sel_hi], chosen)
    if fits:
        return h_lo, h_hi, m_lo, m_hi
    return h_lo, h_hi


def _active_arms(data: Design) -> list[int]:
    """Design arms with a positive allocation probability. An arm with the probability
    zero holds no persons, and the terms of the forced-treatment arms have no score in
    the free-choice arm, so the arm adds nothing to a sum of arm means."""
    pi = np.asarray(data.pi, dtype=float)
    for s in np.flatnonzero(pi <= 0):
        if (data.arm == s).any():
            raise ValueError("a design arm with the allocation probability zero holds persons")
    return [s for s in range(data.m + 1) if pi[s] > 0]


def _arm_mean(data: Design, score: np.ndarray, w: np.ndarray, rows: np.ndarray | None = None,
              fit: np.ndarray | None = None, ht: bool = False) -> tuple[float, np.ndarray]:
    """Sum over the design arms of the weighted mean score among ``rows``, and the
    influence of every person on the sum (zero outside ``rows``); the squared influences
    sum to the squared standard error times the squared number of rows.

    With ``fit`` (persons by arms), the sum is adjusted: the mean over all ``rows`` of the
    fitted means summed over the arms, plus the arm means of the residuals of the scores
    from the fitted mean of the arm of the person. The adjusted sum has the same
    expectation for every ``fit`` that is fixed without the ``rows``, because the design
    arm is independent of the covariates."""
    idx = np.arange(data.n) if rows is None else np.asarray(rows)
    n = idx.size
    value = 0.0
    influence = np.zeros(data.n)
    resid = np.asarray(score, dtype=float).copy()
    if fit is not None:
        total = fit[idx].sum(axis=1)
        value += float(total.mean())
        influence[idx] += total - total.mean()
        resid = resid - fit[np.arange(data.n), data.arm]
    active = _active_arms(data)
    if ht:
        # Horvitz-Thompson form: the mean over all rows of the weighted residual, with
        # ``w`` the inverse probability of the design arm of a person
        for s in active:
            if (data.arm[idx] == s).sum() < 2:
                raise ValueError("a design arm holds fewer than two persons of the fold")
        terms = w[idx] * resid[idx]
        mean = float(terms.mean())
        value += mean
        influence[idx] += (terms - mean) * np.sqrt(n / (n - 1.0))
        return value, influence
    for s in active:
        sel = idx[data.arm[idx] == s]
        if sel.size < 2:
            raise ValueError("a design arm holds fewer than two persons of the fold")
        ws = w[sel]
        mean = float((ws * resid[sel]).sum() / ws.sum())
        value += mean
        factor = np.sqrt(sel.size / (sel.size - 1.0))
        influence[sel] += n * ws * (resid[sel] - mean) / ws.sum() * factor
    return value, influence


@dataclass
class TermBounds:
    """Bounds on PNS with terms selected out of fold, in the form of sums of arm means.

    ``lower`` and ``upper`` are computed from all persons, with standard errors
    ``se_lower`` and ``se_upper`` that treat the folds as independent;
    ``pooled_ci_lower`` and ``pooled_ci_upper`` are the ends of the interval of Imbens
    and Manski on these estimates. ``ci_lower`` and ``ci_upper``
    are the ends of the intersection of the fold intervals, each at the level
    ``1 - (1 - level) / folds``, valid whatever the dependence between the folds;
    ``ci_lower > ci_upper`` marks an empty intersection.

    ``fold_lower``, ``fold_upper``, ``fold_se_lower`` and ``fold_se_upper`` hold the
    estimates and the standard errors of the folds.
    """

    lower: float
    upper: float
    se_lower: float
    se_upper: float
    ci_lower: float
    ci_upper: float
    pooled_ci_lower: float
    pooled_ci_upper: float
    fold_lower: list[float]
    fold_upper: list[float]
    fold_se_lower: list[float]
    fold_se_upper: list[float]


def score_bounds(data: Design, lower_score: np.ndarray, upper_score: np.ndarray,
                 fold_of: np.ndarray, level: float = 0.95,
                 weights: np.ndarray | None = None, lower_fit: np.ndarray | None = None,
                 upper_fit: np.ndarray | None = None, weighting: str = "hajek") -> TermBounds:
    """Estimates and intervals from scores of terms selected out of fold.

    Given the persons outside a fold, the scores of the persons of the fold are
    independent draws, so the fold estimates are sums of sample means with standard
    errors from the sample variances of the scores within the design arms. ``lower_fit``
    and ``upper_fit`` (persons by arms) hold fitted means of the scores from the persons
    outside the fold; the estimates are then adjusted by the fitted means, which lowers
    the variance when the fit is good and leaves the expectation unchanged for every
    fit.

    ``data`` holds the persons; ``lower_score`` and ``upper_score`` hold the score of the
    lower and of the upper term of every person; ``fold_of`` holds the fold of every
    person. ``level`` is the level of the intervals: every fold interval has the level
    ``1 - (1 - level) / folds``. ``weights`` holds the inverse probabilities of the design
    arm of every person given the covariates. With ``weighting = "hajek"`` the weighted
    mean of a design arm is normalized by the sum of the weights in the arm; with
    ``weighting = "horvitz-thompson"`` the estimate is the mean over all persons of the
    weighted scores, unbiased given the persons outside the fold when ``weights`` are the
    exact inverse probabilities, which then are required.
    """
    if weighting not in ("hajek", "horvitz-thompson"):
        raise ValueError("weighting must be 'hajek' or 'horvitz-thompson'")
    ht = weighting == "horvitz-thompson"
    if ht and weights is None:
        raise ValueError("the Horvitz-Thompson form needs the inverse probabilities")
    w = np.asarray(weights, dtype=float) if ht else _unit_weights(data, weights)
    folds = np.unique(fold_of)
    fold_level = 1.0 - (1.0 - level) / folds.size
    f_lo, f_hi, f_se_lo, f_se_hi, cis = [], [], [], [], []
    for f in folds:
        rows = np.flatnonzero(fold_of == f)
        lo, inf_lo = _arm_mean(data, lower_score, w, rows, lower_fit, ht)
        hi, inf_hi = _arm_mean(data, upper_score, w, rows, upper_fit, ht)
        se_lo = float(np.sqrt((inf_lo ** 2).sum()) / rows.size)
        se_hi = float(np.sqrt((inf_hi ** 2).sum()) / rows.size)
        f_lo.append(lo)
        f_hi.append(hi)
        f_se_lo.append(se_lo)
        f_se_hi.append(se_hi)
        cis.append(imbens_manski(lo, hi, se_lo, se_hi, fold_level))
    lower, inf_lo = _arm_mean(data, lower_score, w, None, lower_fit, ht)
    upper, inf_hi = _arm_mean(data, upper_score, w, None, upper_fit, ht)
    se_lo = float(np.sqrt((inf_lo ** 2).sum()) / data.n)
    se_hi = float(np.sqrt((inf_hi ** 2).sum()) / data.n)
    pooled = imbens_manski(lower, upper, se_lo, se_hi, level)
    return TermBounds(lower, upper, se_lo, se_hi,
                      float(max(c[0] for c in cis)), float(min(c[1] for c in cis)),
                      pooled[0], pooled[1], f_lo, f_hi, f_se_lo, f_se_hi)


def stratum_term_bounds(data: Design, memberships: np.ndarray, fold_of: np.ndarray,
                        train_memberships: Sequence[np.ndarray] | None = None,
                        shrink: float = 20.0, level: float = 0.95,
                        weights: np.ndarray | None = None, x: int = 1, y: int = 1,
                        adjust: bool = True, weighting: str = "hajek") -> TermBounds:
    """Stratified bounds on PNS with the binding terms of every stratum selected out of
    fold, estimated as sums of arm means with standard errors in closed form. The target
    is the target of :func:`ibstrata.stratify.selected_term_bounds`; no stratum is
    merged, because a stratum enters only through the scores of its persons. With
    ``adjust`` the estimates are adjusted by the stratum proportions of the persons
    outside the fold, which removes the variance from unequal shares of the strata in
    the design arms.

    ``data``, ``memberships``, ``fold_of``, ``train_memberships``, ``shrink``,
    ``weights``, ``x`` and ``y`` are the arguments of :func:`stratum_scores`; ``level`` is
    the level of the intervals of :func:`score_bounds`, and ``weighting`` the form of the
    weighted arm means of :func:`score_bounds`.
    """
    h_lo, h_hi, m_lo, m_hi = stratum_scores(data, memberships, fold_of, train_memberships,
                                            shrink, weights, x, y, fits=True)
    if not adjust:
        m_lo = m_hi = None
    return score_bounds(data, h_lo, h_hi, fold_of, level, weights, m_lo, m_hi, weighting)


def unit_term_bounds(data: Design, fitted: np.ndarray, fold_of: np.ndarray,
                     level: float = 0.95, weights: np.ndarray | None = None,
                     x: int = 1, y: int = 1, adjust: bool = True) -> TermBounds:
    """Bounds on PNS with the terms of every person selected at a fitted distribution of
    the arm-augmented outcome. ``fitted[i]`` comes from a relevance model fitted without
    the fold of person ``i``. Every selection gives valid bounds; the bounds reach the
    bounds of the full covariates when the fitted distribution has the binding terms of
    the distribution of the person. With ``adjust`` the estimates are adjusted by the
    fitted means of the selected terms, the augmented form of the dual bounds.

    ``data`` holds the persons of a binary design and ``fold_of`` the fold of every
    person. ``level`` and ``weights`` pass to :func:`score_bounds`; ``x`` and ``y`` are
    the indices of the treatment and of the outcome of interest.
    """
    i_lo, i_hi = fitted_terms(fitted, data.pi, x, y)
    h_lo, h_hi = term_scores(data, i_lo, i_hi, x, y)
    m_lo = m_hi = None
    if adjust:
        m_lo, m_hi = term_fits(fitted, i_lo, i_hi, data.pi, x, y)
    return score_bounds(data, h_lo, h_hi, fold_of, level, weights, m_lo, m_hi)


def crossfit_fitted(data: Design, make_model: Callable[[], object], folds: int = 2,
                    seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Fitted distributions of the arm-augmented outcome for every person from a
    relevance model fitted without the fold of the person. ``make_model`` returns a new
    model with ``fit(data)`` and ``predict(data)``; the folds are those of
    :func:`ibstrata.stratify.crossfit` with the same ``seed``."""
    fold_of = _fold_labels(data, folds, np.random.default_rng(seed))
    fitted = np.zeros((data.n, data.n_cells))
    for f in range(folds):
        model = make_model().fit(data.subset(np.flatnonzero(fold_of != f)))
        rows = np.flatnonzero(fold_of == f)
        fitted[rows] = model.predict(data.subset(rows))
    return fitted, fold_of


@dataclass
class AverageBounds:
    """Average over the persons of the bounds evaluated at fitted distributions, with
    the standard errors of the two averages and the interval of Imbens and Manski built
    on them. The fitted distributions enter as if they were exact, so the averages carry
    the error of the fit: noise in the fitted distributions moves the lower average upward
    and the upper average downward, and a fit shrunk toward the pooled distribution moves
    the lower average downward and the upper average upward.

    ``lower`` and ``upper`` are the two averages, ``se_lower`` and ``se_upper`` the
    standard errors, and ``ci_lower`` and ``ci_upper`` the ends of the interval.
    """

    lower: float
    upper: float
    se_lower: float
    se_upper: float
    ci_lower: float
    ci_upper: float


def fitted_average_bounds(fitted: np.ndarray, pi: np.ndarray, level: float = 0.95,
                          x: int = 1, y: int = 1) -> AverageBounds:
    """Plug-in estimate of the bounds of the full covariates: the Tian-Pearl bounds at
    the fitted distribution of every person, averaged over the persons.

    ``fitted`` holds one distribution per person and ``pi`` the allocation probabilities
    of the three design arms. ``level`` is the level of the interval; ``x`` and ``y`` are
    the indices of the treatment and of the outcome of interest.
    """
    a_lo, a_hi = pns_terms(x, y)
    p = np.atleast_2d(fitted) / np.asarray(pi, dtype=float)[arm_index(2, 2)][None, :]
    lo = (p @ a_lo.T).max(axis=1)
    hi = (p @ a_hi.T).min(axis=1)
    n = lo.size
    se_lo = float(lo.std(ddof=1) / np.sqrt(n))
    se_hi = float(hi.std(ddof=1) / np.sqrt(n))
    ci = imbens_manski(float(lo.mean()), float(hi.mean()), se_lo, se_hi, level)
    return AverageBounds(float(lo.mean()), float(hi.mean()), se_lo, se_hi, ci[0], ci[1])


def _proportion_covariance(data: Design) -> tuple[np.ndarray, np.ndarray]:
    """Arm-conditional cell proportions of the whole sample and their covariance."""
    arm_of_cell = arm_index(2, 2)
    cells = data.cell()
    p = np.zeros(8)
    cov = np.zeros((8, 8))
    for s in _active_arms(data):
        idx = np.flatnonzero(arm_of_cell == s)
        n_s = int((data.arm == s).sum())
        if n_s < 2:
            raise ValueError("a design arm holds fewer than two persons")
        ps = np.bincount(cells[data.arm == s], minlength=8)[idx] / n_s
        p[idx] = ps
        cov[np.ix_(idx, idx)] = (np.diag(ps) - np.outer(ps, ps)) / n_s
    return p, cov


def _max_quantile(a: np.ndarray, cov: np.ndarray, level: float, sign: float,
                  rng: np.random.Generator, draws: int) -> tuple[float, np.ndarray]:
    """Quantile of the largest standardized error among the terms with positive
    variance (``sign = 1``: errors upward; ``sign = -1``: errors downward), and the
    standard errors of all terms."""
    var = np.einsum("ij,jk,ik->i", a, cov, a)
    keep = var > 1e-14
    se = np.sqrt(np.where(keep, var, 0.0))
    if not keep.any():
        return 0.0, se
    c = a[keep] @ cov @ a[keep].T
    d = np.sqrt(np.diag(c))
    z = rng.multivariate_normal(np.zeros(int(keep.sum())), c / np.outer(d, d), size=draws,
                                method="svd")
    return float(np.quantile((sign * z).max(axis=1), level)), se


@dataclass
class SimultaneousInterval:
    """Bounds without strata from the whole sample and an interval whose critical value
    covers all terms of a bound at once: ``lower`` and ``upper`` are the Tian-Pearl bounds
    at the sample proportions; ``ci_lower`` is the largest of the lower terms after
    subtracting the critical value times the standard error of each term, and
    ``ci_upper`` the smallest of the upper terms after adding it."""

    lower: float
    upper: float
    ci_lower: float
    ci_upper: float


def simultaneous_interval(data: Design, level: float = 0.95, draws: int = 4000,
                          seed: int = 0, x: int = 1, y: int = 1,
                          arms: str = "all") -> SimultaneousInterval:
    """Interval for PNS without strata that keeps its level at the ends of the identified
    set when terms of a bound are close or tied.

    Every term of a bound is an affine function of sample proportions. For the lower end
    the critical value is the ``level`` quantile of the largest standardized error among
    the lower terms, drawn from the normal distribution with the estimated correlation of
    the terms, so with probability ``level`` in large samples no lower term exceeds its
    population value by more than the critical value times its standard error; the upper
    end is treated in the same way. A parameter at one end of the identified set is then
    covered with probability at least ``level``.

    ``data`` holds the persons of a binary design. ``draws`` is the number of normal draws
    for the critical values and ``seed`` the seed of the draws; ``x`` and ``y`` are the
    indices of the treatment and of the outcome of interest. ``arms = "forced"`` restricts the terms to the terms of the two forced-treatment
    arms (:func:`ibstrata.stratify.pns_terms`).
    """
    _check_binary(data)
    _check_terms(data.pi, arms)
    a_lo, a_hi = pns_terms(x, y, arms)
    p, cov = _proportion_covariance(data)
    rng = np.random.default_rng(seed)
    lo_t, hi_t = a_lo @ p, a_hi @ p
    c_lo, se_lo = _max_quantile(a_lo, cov, level, 1.0, rng, draws)
    c_hi, se_hi = _max_quantile(a_hi, cov, level, -1.0, rng, draws)
    return SimultaneousInterval(float(lo_t.max()), float(hi_t.min()),
                                float(max((lo_t - c_lo * se_lo).max(), 0.0)),
                                float(min((hi_t + c_hi * se_hi).min(), 1.0)))


def intersect(first: tuple[float, float], second: tuple[float, float]) -> tuple[float, float]:
    """Intersection of two intervals; a lower end above the upper end marks an empty
    intersection. Two intervals at the level ``1 - alpha / 2`` give an intersection that
    covers the parameter with probability at least ``1 - alpha`` whatever their
    dependence.

    ``first`` and ``second`` hold the lower and the upper end of the two intervals.
    """
    return max(first[0], second[0]), min(first[1], second[1])


@dataclass
class CandidateBounds:
    """Confidence bounds from several candidate selections of terms (Ji, Lei and
    Spector, 2023, selection among first-stage models in its cross-fitted form):
    ``ci_lower`` is the largest lower confidence bound of a candidate and ``ci_upper``
    the smallest upper confidence bound, with one critical value for all candidates of a
    side. ``lower`` and ``upper`` hold the estimates of the candidates.

    ``chosen_lower`` and ``chosen_upper`` are the indices of the candidates giving the
    two confidence bounds.
    """

    lower: list[float]
    upper: list[float]
    ci_lower: float
    ci_upper: float
    chosen_lower: int
    chosen_upper: int


def candidate_bounds(data: Design, candidates: Sequence[tuple[np.ndarray, np.ndarray]],
                     level: float = 0.95, draws: int = 4000, seed: int = 0,
                     weights: np.ndarray | None = None) -> CandidateBounds:
    """Selection among candidate scores of terms selected out of fold.

    ``candidates`` holds pairs of lower and upper scores, for example the scores of one
    pair of terms for all persons, of terms per stratum and of terms per person. The
    critical value of a side is the quantile, at the level ``1 - (1 - level) / 2``, of
    the largest standardized error among the candidates, drawn from the normal
    distribution with the estimated correlation of the candidate estimates. Every
    candidate is a valid bound, so the largest lower and the smallest upper confidence
    bound cover the identified set with probability at least ``level`` in large samples
    under the conditions of the cross-fitted bounds of Ji, Lei and Spector.

    ``data`` holds the persons. ``draws`` is the number of normal draws for the critical
    values and ``seed`` the seed of the draws. ``weights`` holds the inverse probabilities
    of the design arm of every person given the covariates.
    """
    w = _unit_weights(data, weights)
    rng = np.random.default_rng(seed)
    side_level = 1.0 - (1.0 - level) / 2.0
    out = []
    for side, sign in ((0, 1.0), (1, -1.0)):
        values, infl = [], []
        for cand in candidates:
            v, i = _arm_mean(data, np.asarray(cand[side], dtype=float), w)
            values.append(v)
            infl.append(i)
        values = np.array(values)
        infl = np.array(infl)
        se = np.sqrt((infl ** 2).sum(axis=1)) / data.n
        keep = se > 1e-12
        crit = 0.0
        if keep.any():
            c = infl[keep] @ infl[keep].T
            d = np.sqrt(np.diag(c))
            z = rng.multivariate_normal(np.zeros(int(keep.sum())), c / np.outer(d, d),
                                        size=draws, method="svd")
            crit = float(np.quantile((sign * z).max(axis=1), side_level))
        bound = values - sign * crit * se
        best = int(bound.argmax()) if side == 0 else int(bound.argmin())
        out.append((values.tolist(), float(bound[best]), best))
    (lo_vals, ci_lo, k_lo), (hi_vals, ci_hi, k_hi) = out
    return CandidateBounds(lo_vals, hi_vals, max(ci_lo, 0.0), min(ci_hi, 1.0), k_lo, k_hi)


def normal_interval(lower: float, upper: float, se_lower: float, se_upper: float,
                    level: float = 0.95) -> tuple[float, float]:
    """Interval for the identified set from two one-sided normal confidence bounds, each
    at the level ``1 - (1 - level) / 2``.

    ``lower`` and ``upper`` are the estimates of the bounds, ``se_lower`` and
    ``se_upper`` the standard errors. The interval is cut to ``[0, 1]``.
    """
    c = float(norm.ppf(1.0 - (1.0 - level) / 2.0))
    return max(0.0, lower - c * se_lower), min(1.0, upper + c * se_upper)


def fold_scores(data: Design, fold_of: np.ndarray, maps: Sequence[tuple[str, object] | None],
                shrink: float = 20.0, weights: np.ndarray | None = None,
                x: int = 1, y: int = 1, arms: str = "all"
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scores and fitted means of selection maps that differ between the folds.

    ``maps[f]`` is the map of fold ``f``, fitted without the persons of the fold:
    ``None`` for one pair of terms for all persons, ``("strata", encoder)`` for one pair
    of terms per stratum of an encoder with ``memberships(data)``, and ``("person",
    model)`` for the terms of every person at the fitted distribution of a relevance model
    with ``predict(data)``. One pair of terms and the pairs of the strata are selected
    from the proportions of the persons outside the fold, shrunk as in
    :func:`stratum_scores`. The function returns the lower scores, the upper scores and
    their fitted means (persons by arms), the arguments of :func:`score_bounds`.

    ``fold_of`` holds the fold of every person, and the maps follow the order of the
    sorted fold labels. ``shrink`` is the weight, in persons per design arm, of the pooled
    proportions in the selection; ``weights`` holds the inverse probabilities of the
    design arm of every person given the covariates; ``x`` and ``y`` are the indices of
    the treatment and of the outcome of interest. ``arms = "forced"`` restricts the terms to the terms of the two forced-treatment
    arms (:func:`ibstrata.stratify.pns_terms`).
    """
    _check_binary(data)
    _check_terms(data.pi, arms)
    a_lo, a_hi = pns_terms(x, y, arms)
    arm_of_cell = arm_index(2, 2)
    cells = data.cell()
    w = _unit_weights(data, weights)
    onehot = np.eye(8)[cells] * w[:, None]
    h_lo, h_hi = np.zeros(data.n), np.zeros(data.n)
    m_lo, m_hi = np.zeros((data.n, 3)), np.zeros((data.n, 3))
    folds = np.unique(fold_of)
    if len(maps) != folds.size:
        raise ValueError("one map per fold is needed")
    for f, fold_map in zip(folds, maps):
        test = np.flatnonzero(fold_of == f)
        train = np.flatnonzero(fold_of != f)
        kind, fitted_map = ("strata", None) if fold_map is None else fold_map
        if kind == "person":
            fitted = fitted_map.predict(data.subset(test))
            i_lo, i_hi = fitted_terms(fitted, data.pi, x, y, arms)
            h_lo[test], h_hi[test] = a_lo[i_lo, cells[test]], a_hi[i_hi, cells[test]]
            m_lo[test], m_hi[test] = term_fits(fitted, i_lo, i_hi, data.pi, x, y, arms)
            continue
        if kind != "strata":
            raise ValueError("a map is None, ('strata', encoder) or ('person', model)")
        if fitted_map is None:
            g_train, g_test = np.ones((train.size, 1)), np.ones((test.size, 1))
        else:
            g_train = np.asarray(fitted_map.memberships(data.subset(train)), dtype=float)
            g_test = np.asarray(fitted_map.memberships(data.subset(test)), dtype=float)
        chosen = _shrunk_proportions(g_train, onehot[train], arm_of_cell, shrink)
        sel_lo = (chosen @ a_lo.T).argmax(axis=1)
        sel_hi = (chosen @ a_hi.T).argmin(axis=1)
        h_lo[test] = (g_test * a_lo[sel_lo][:, cells[test]].T).sum(axis=1)
        h_hi[test] = (g_test * a_hi[sel_hi][:, cells[test]].T).sum(axis=1)
        m_lo[test] = g_test @ _arm_sums(a_lo[sel_lo], chosen)
        m_hi[test] = g_test @ _arm_sums(a_hi[sel_hi], chosen)
    return h_lo, h_hi, m_lo, m_hi


def map_bounds(train: Design, fold_map: tuple[str, object] | None, new: Design,
               distributions: np.ndarray, shrink: float = 20.0,
               weights: np.ndarray | None = None, x: int = 1, y: int = 1,
               arms: str = "all") -> tuple[float, float]:
    """Bounds of a selection map at given distributions of the arm-augmented outcome.

    ``fold_map`` is a map in the form of :func:`fold_scores`, fitted on the persons of
    ``train``, whose shrunk proportions also select the terms of strata and of the one
    pair of terms. ``distributions`` holds one distribution of the arm-augmented outcome
    for every person of ``new``, for example the exact distributions of a simulated
    population at the covariates of an evaluation sample. The function returns the means
    over the persons of ``new`` of the selected lower term and of the selected upper term
    at these distributions: the population value of the bounds of the map when the
    distributions are exact, the target of the estimates of :func:`score_bounds` in the
    fold that the map serves. ``weights`` are weights of the persons of ``train``.

    ``shrink`` is the weight, in persons per design arm, of the pooled proportions in the
    selection; ``x`` and ``y`` are the indices of the treatment and of the outcome of
    interest. ``arms = "forced"`` restricts the terms to the terms of the two forced-treatment
    arms (:func:`ibstrata.stratify.pns_terms`).
    """
    _check_binary(train)
    a_lo, a_hi = pns_terms(x, y, arms)
    arm_of_cell = arm_index(2, 2)
    q = np.atleast_2d(np.asarray(distributions, dtype=float))
    if q.shape[0] != new.n:
        raise ValueError("one distribution per person of new is needed")
    p = _arm_conditional(q, train.pi, arms)
    lo, hi = p @ a_lo.T, p @ a_hi.T
    idx = np.arange(new.n)
    kind, fitted_map = ("strata", None) if fold_map is None else fold_map
    if kind == "person":
        i_lo, i_hi = fitted_terms(fitted_map.predict(new), train.pi, x, y, arms)
        return float(lo[idx, i_lo].mean()), float(hi[idx, i_hi].mean())
    if kind != "strata":
        raise ValueError("a map is None, ('strata', encoder) or ('person', model)")
    w = _unit_weights(train, weights)
    onehot = np.eye(8)[train.cell()] * w[:, None]
    if fitted_map is None:
        g_train, g_new = np.ones((train.n, 1)), np.ones((new.n, 1))
    else:
        g_train = np.asarray(fitted_map.memberships(train), dtype=float)
        g_new = np.asarray(fitted_map.memberships(new), dtype=float)
    chosen = _shrunk_proportions(g_train, onehot, arm_of_cell, shrink)
    sel_lo = (chosen @ a_lo.T).argmax(axis=1)
    sel_hi = (chosen @ a_hi.T).argmin(axis=1)
    return (float((g_new * lo[:, sel_lo]).sum(axis=1).mean()),
            float((g_new * hi[:, sel_hi]).sum(axis=1).mean()))


@dataclass
class LabelBounds:
    """Bounds on PNS for the persons of one label, with terms selected out of fold.

    ``lower`` and ``upper`` average the fold bounds with the shares of the folds in the
    label; the standard errors treat the folds as independent; ``ci_lower`` and
    ``ci_upper`` are the limits of the interval of Imbens and Manski at the level of the
    family of labels.

    ``label`` is the label, ``share`` the share of the persons with the label, and
    ``se_lower`` and ``se_upper`` the standard errors of the two bounds.
    """

    label: int
    share: float
    lower: float
    upper: float
    se_lower: float
    se_upper: float
    ci_lower: float
    ci_upper: float


def label_bounds(data: Design, labels: np.ndarray, fold_of: np.ndarray,
                 lower_score: np.ndarray, upper_score: np.ndarray, level: float = 0.95,
                 joint: bool = True) -> list[LabelBounds]:
    """Bounds on PNS for the persons of every label, from scores of terms selected out of
    fold.

    ``labels`` holds one label per person, fixed without the fold of the person, such as
    the stratum of a cross-fitted encoder. For every fold and label the bounds are sums
    over the design arms of the mean score among the persons of the label in the fold.
    A label enters the result when every fold holds two or more of its persons in every
    design arm. With ``joint`` every interval has the level ``1 - (1 - level) / K`` for
    the ``K`` labels of the result, so the intervals cover the bounds of all labels at
    once with a probability of at least ``level`` by the Bonferroni inequality.

    ``data`` holds the persons and ``fold_of`` the fold of every person; ``lower_score``
    and ``upper_score`` hold the score of the lower and of the upper term of every person.
    The result is a list with one :class:`LabelBounds` per label.
    """
    labels = np.asarray(labels)
    folds = np.unique(fold_of)
    arms = range(data.m + 1)
    parts = {}
    for t in np.unique(labels):
        rows = []
        for f in folds:
            est = np.zeros(2)
            var = np.zeros(2)
            size = 0
            for s in arms:
                sel = (labels == t) & (fold_of == f) & (data.arm == s)
                if sel.sum() < 2:
                    rows = None
                    break
                size += int(sel.sum())
                for j, score in enumerate((lower_score, upper_score)):
                    est[j] += float(score[sel].mean())
                    var[j] += float(score[sel].var(ddof=1) / sel.sum())
            if rows is None:
                break
            rows.append((est, var, size))
        if rows is not None:
            parts[int(t)] = rows
    if not parts:
        return []
    label_level = 1.0 - (1.0 - level) / len(parts) if joint else level
    out = []
    for t, rows in parts.items():
        size = np.array([r[2] for r in rows], dtype=float)
        share = size / size.sum()
        est = sum(sh * r[0] for sh, r in zip(share, rows))
        se = np.sqrt(sum(sh ** 2 * r[1] for sh, r in zip(share, rows)))
        lo, hi = imbens_manski(float(est[0]), float(est[1]), float(se[0]), float(se[1]),
                               label_level)
        out.append(LabelBounds(t, float(size.sum() / data.n), float(est[0]), float(est[1]),
                               float(se[0]), float(se[1]), lo, hi))
    return out


__all__ = [
    "AverageBounds",
    "CandidateBounds",
    "LabelBounds",
    "SimultaneousInterval",
    "TermBounds",
    "candidate_bounds",
    "crossfit_fitted",
    "fitted_average_bounds",
    "fitted_terms",
    "fold_scores",
    "intersect",
    "label_bounds",
    "map_bounds",
    "normal_interval",
    "score_bounds",
    "simultaneous_interval",
    "stratum_scores",
    "stratum_term_bounds",
    "term_fits",
    "term_scores",
    "unit_term_bounds",
]
