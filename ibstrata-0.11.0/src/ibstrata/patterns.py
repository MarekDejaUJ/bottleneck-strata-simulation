"""Binding patterns of the Tian-Pearl PNS bounds and the width lost by a stratifier.

The lower bound is the largest of four affine terms and the upper bound the smallest of
four affine terms of the distribution of the arm-augmented outcome. The binding pattern
of a distribution is the pair of the first binding lower term and the first binding upper
term. The width of the bounds, the smallest of the sixteen pair widths, is a concave and
piecewise-linear function of the distribution, an impurity in the sense of the partition
theory of classification trees (Chou, 1991; Burshtein et al., 1992) with the pairs of
terms as actions.

All functions take rows of distributions of the arm-augmented outcome of a binary design
in the layout of :mod:`ibstrata.bounds.arms` and the allocation probabilities of the
three design arms.
"""

from __future__ import annotations

import numpy as np

from .bounds.arms import arm_index
from .stratify import pair_widths, pns_terms


def _conditional(q: np.ndarray, pi: np.ndarray) -> np.ndarray:
    q = np.atleast_2d(np.asarray(q, dtype=float))
    return q / np.asarray(pi, dtype=float)[arm_index(2, 2)][None, :]


def term_values(q: np.ndarray, pi: np.ndarray, x: int = 1, y: int = 1,
                arms: str = "all") -> tuple[np.ndarray, np.ndarray]:
    """Values of the four lower and the four upper terms at every row of ``q``.

    ``pi`` holds the allocation probabilities of the three design arms; ``x`` and ``y``
    are the indices of the treatment and of the outcome of interest. ``arms = "forced"`` restricts the terms to the terms of the two forced-treatment
    arms (:func:`ibstrata.stratify.pns_terms`).
    """
    a_lo, a_hi = pns_terms(x, y, arms)
    p = _conditional(q, pi)
    return p @ a_lo.T, p @ a_hi.T


def binding_pattern(q: np.ndarray, pi: np.ndarray, x: int = 1, y: int = 1
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Index of the first binding lower term and of the first binding upper term at every
    row of ``q``.

    ``pi``, ``x`` and ``y`` are the arguments of :func:`term_values`.
    """
    lo, hi = term_values(q, pi, x, y)
    return lo.argmax(axis=1), hi.argmin(axis=1)


def margin(q: np.ndarray, pi: np.ndarray, x: int = 1, y: int = 1) -> np.ndarray:
    """Gap between the narrowest and the second narrowest pair of terms at every row of
    ``q``: the distance of the row from a change of its binding pattern, in units of
    width.

    ``pi``, ``x`` and ``y`` are the arguments of :func:`term_values`.
    """
    w = np.sort(pair_widths(q, pi, x, y), axis=1)
    return w[:, 1] - w[:, 0]


def _weights(q: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    n = np.atleast_2d(q).shape[0]
    w = np.full(n, 1.0 / n) if weights is None else np.asarray(weights, dtype=float)
    return w / w.sum()


def stratified_width(q: np.ndarray, memberships: np.ndarray, pi: np.ndarray,
                     weights: np.ndarray | None = None, x: int = 1, y: int = 1
                     ) -> tuple[float, float]:
    """Population lower and upper bound of a stratifier with memberships ``P(t | row)``
    on rows of exact distributions: the bounds at the mean distribution of every stratum,
    averaged over the strata.

    ``q`` holds one distribution per row and ``weights`` the probabilities of the rows,
    equal by default; ``pi``, ``x`` and ``y`` are the arguments of :func:`term_values`.
    """
    w = _weights(q, weights)
    g = np.asarray(memberships, dtype=float) * w[:, None]
    p_t = g.sum(axis=0)
    keep = p_t > 0
    q_t = (g[:, keep].T @ np.atleast_2d(q)) / p_t[keep][:, None]
    lo, hi = term_values(q_t, pi, x, y)
    return float(p_t[keep] @ lo.max(axis=1)), float(p_t[keep] @ hi.min(axis=1))


def width_lost(q: np.ndarray, memberships: np.ndarray, pi: np.ndarray,
               weights: np.ndarray | None = None, x: int = 1, y: int = 1) -> float:
    """Width lost by a stratifier against the rows of ``q`` as their own strata,
    ``(L_C - L_T) + (U_T - U_C)``.

    ``memberships`` holds the memberships of every row in the strata; ``pi``,
    ``weights``, ``x`` and ``y`` are the arguments of :func:`stratified_width`.
    """
    w = _weights(q, weights)
    lo, hi = term_values(q, pi, x, y)
    full = float(w @ (hi.min(axis=1) - lo.max(axis=1)))
    lower, upper = stratified_width(q, memberships, pi, w, x, y)
    return (upper - lower) - full


def pattern_cells(q: np.ndarray, memberships: np.ndarray, pi: np.ndarray,
                  weights: np.ndarray | None = None, x: int = 1, y: int = 1
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cells of the refinement of a stratifier by the binding pattern.

    Returns the probability ``P(t, b)`` of every cell, the stratum ``t`` and the pattern
    ``b`` (``4 * lower + upper``) of the cell, and the mean distribution ``q_{t,b}`` of
    the rows of the cell. Soft memberships spread a row over the strata.

    ``q``, ``pi``, ``weights``, ``x`` and ``y`` are the arguments of
    :func:`stratified_width`.
    """
    q = np.atleast_2d(np.asarray(q, dtype=float))
    w = _weights(q, weights)
    g = np.asarray(memberships, dtype=float) * w[:, None]
    i_lo, i_hi = binding_pattern(q, pi, x, y)
    patt = 4 * i_lo + i_hi
    k = g.shape[1]
    mass = np.zeros((k, 16))
    total = np.zeros((k, 16, q.shape[1]))
    for b in np.unique(patt):
        rows = patt == b
        mass[:, b] = g[rows].sum(axis=0)
        total[:, b, :] = g[rows].T @ q[rows]
    t_idx, b_idx = np.nonzero(mass > 0)
    p_tb = mass[t_idx, b_idx]
    return p_tb, t_idx, b_idx, total[t_idx, b_idx] / p_tb[:, None]


def pattern_loss(q: np.ndarray, memberships: np.ndarray, pi: np.ndarray,
                 weights: np.ndarray | None = None, x: int = 1, y: int = 1) -> float:
    """Width lost by a stratifier, computed from the binding patterns of the strata: for
    every stratum the smallest, over the sixteen pairs of terms, of the expected gap
    between the pair and the binding pair of a pattern, with the patterns weighted by
    their shares in the stratum. Equal to :func:`width_lost`.

    ``q``, ``memberships``, ``pi``, ``weights``, ``x`` and ``y`` are the arguments of
    :func:`width_lost`.
    """
    p_tb, t_idx, b_idx, q_tb = pattern_cells(q, memberships, pi, weights, x, y)
    w = pair_widths(q_tb, pi, x, y)
    gap = w - w[np.arange(w.shape[0]), b_idx][:, None]
    loss = 0.0
    for t in np.unique(t_idx):
        rows = t_idx == t
        loss += float((p_tb[rows, None] * gap[rows]).sum(axis=0).min())
    return loss


def _kl_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.clip(a, 1e-300, None)
    b = np.clip(b, 1e-300, None)
    return (a * (np.log(a) - np.log(b))).sum(axis=1)


def pattern_information(q: np.ndarray, memberships: np.ndarray, pi: np.ndarray,
                        weights: np.ndarray | None = None, x: int = 1, y: int = 1) -> float:
    """Conditional mutual information ``I(B; V | T)`` in nats between the binding pattern
    ``B`` of a row and the arm-augmented outcome ``V`` given the stratum ``T``. The
    information is at most ``I(C; V | T)``, the information between the rows and ``V``
    given the stratum, and vanishes when every stratum holds one binding pattern.

    ``q``, ``memberships``, ``pi``, ``weights``, ``x`` and ``y`` are the arguments of
    :func:`width_lost`.
    """
    q = np.atleast_2d(np.asarray(q, dtype=float))
    w = _weights(q, weights)
    g = np.asarray(memberships, dtype=float) * w[:, None]
    p_t = g.sum(axis=0)
    q_t = np.zeros((g.shape[1], q.shape[1]))
    keep = p_t > 0
    q_t[keep] = (g[:, keep].T @ q) / p_t[keep][:, None]
    p_tb, t_idx, _, q_tb = pattern_cells(q, memberships, pi, w, x, y)
    return float(max(p_tb @ _kl_rows(q_tb, q_t[t_idx]), 0.0))


def covariate_information(q: np.ndarray, memberships: np.ndarray,
                          weights: np.ndarray | None = None) -> float:
    """Conditional mutual information ``I(C; V | T)`` in nats between the rows and the
    arm-augmented outcome given the stratum, ``sum P(t, c) KL(q_c || q_t)``.

    ``q`` holds one distribution per row, ``memberships`` the memberships of every row in
    the strata and ``weights`` the probabilities of the rows, equal by default.
    """
    q = np.atleast_2d(np.asarray(q, dtype=float))
    w = _weights(q, weights)
    g = np.asarray(memberships, dtype=float) * w[:, None]
    p_t = g.sum(axis=0)
    keep = p_t > 0
    q_t = (g[:, keep].T @ q) / p_t[keep][:, None]
    logq = np.log(np.clip(q, 1e-300, None))
    cross = q @ np.log(np.clip(q_t, 1e-300, None)).T
    kl = (q * logq).sum(axis=1)[:, None] - cross
    return float(max((g[:, keep] * kl).sum(), 0.0))


def pattern_error(q: np.ndarray, memberships: np.ndarray, pi: np.ndarray,
                  weights: np.ndarray | None = None, x: int = 1, y: int = 1) -> float:
    """Probability that the binding pattern of a row differs from the most frequent
    binding pattern of the stratum of the row.

    ``q``, ``memberships``, ``pi``, ``weights``, ``x`` and ``y`` are the arguments of
    :func:`width_lost`.
    """
    p_tb, t_idx, _, _ = pattern_cells(q, memberships, pi, weights, x, y)
    best = 0.0
    for t in np.unique(t_idx):
        best += float(p_tb[t_idx == t].max())
    return float(1.0 - best)
