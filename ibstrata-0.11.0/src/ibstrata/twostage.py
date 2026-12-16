"""Two-stage selection of binding terms: a reach-practice bottleneck compresses the
pre-treatment features into the memberships of the reach and practice regimes, and a
latent class model of the arm-augmented outcome with the memberships as its covariates
gives the fitted distribution of every person, at which the binding Tian-Pearl terms of
the person are selected.

The latent class model is the one of the proposed estimator of the method study: on an
inner split in halves, the penalty of the logistic first-stage model and, for every number
of classes, the penalty of the latent class model are chosen by the log probability of the
observed cells of the second half, and the number of classes with the largest log
probability is kept; the model is refitted on all persons of the training sample from the
k-means clusters of the fitted distributions of the logistic model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .choice import inner_split, log_probability
from .latent import LatentClassRelevance
from .strata import DistributionEncoder
from .stratify import Design, LogisticRelevance

K_VALUES = (2, 3, 4, 6)
LOGISTIC_PENALTIES = (1.0, 10.0, 100.0)
CLASS_PENALTIES = (1.0, 10.0, 30.0)


def memberships_design(encoder, data: Design) -> Design:
    """The persons of ``data`` with the reach and practice memberships that ``encoder``
    (a fitted :class:`ibstrata.stratify.ReachPracticeEncoder`) assigns as their features."""
    ga, gm = encoder.regime_memberships(data)
    return Design(data.arm, data.x, data.y, np.hstack([ga, gm]), data.m, data.n_y, data.pi)


@dataclass
class MembershipModel:
    """A fitted model whose covariates are the memberships that one fitted bottleneck
    assigns: ``predict(data)`` maps the persons of ``data`` through ``encoder`` and
    returns the fitted distributions of ``model``."""

    encoder: object
    model: object

    def predict(self, data: Design) -> np.ndarray:
        """Fitted distributions of the arm-augmented outcome of the persons of ``data``."""
        return self.model.predict(memberships_design(self.encoder, data))


@dataclass
class TunedClasses:
    """The tuned latent class model of one training sample and its choices: ``model`` is
    the fitted :class:`ibstrata.latent.LatentClassRelevance`, ``k`` its number of classes,
    ``penalty`` its penalty, ``logistic_penalty`` the penalty of the logistic first-stage
    model of the start, and ``fit`` the log probability of every number of classes on the
    second half of the inner split."""

    model: LatentClassRelevance
    k: int
    penalty: float
    logistic_penalty: float
    fit: dict = field(default_factory=dict)


def _clusters(k: int, seed: int, part: Design, model) -> DistributionEncoder:
    return DistributionEncoder(k=k, rule="kmeans", seed=seed).fit(part, model=model)


def tuned_classes(part: Design, split_seed=0, kseed: int = 0,
                  k_values: Sequence[int] = K_VALUES,
                  logistic_penalties: Sequence[float] = LOGISTIC_PENALTIES,
                  class_penalties: Sequence[float] = CLASS_PENALTIES) -> TunedClasses:
    """Fit the latent class model of the proposed estimator on the persons of ``part``.

    ``split_seed`` seeds the inner split in halves (:func:`ibstrata.choice.inner_split`),
    ``kseed`` the k-means clusters of the start; ``k_values``, ``logistic_penalties`` and
    ``class_penalties`` are the candidates. Ties keep the first candidate.
    """
    inner = inner_split(part, split_seed)
    fit_part = part.subset(np.flatnonzero(inner == 0))
    val_rows = np.flatnonzero(inner == 1)
    logistic = {p: LogisticRelevance(p).fit(fit_part) for p in logistic_penalties}
    fit_log = {p: log_probability(m, part, val_rows) for p, m in logistic.items()}
    p_log = max(logistic_penalties, key=lambda p: fit_log[p])
    fit_class, p_class = {}, {}
    for k in k_values:
        start = _clusters(k, kseed, fit_part, logistic[p_log]).memberships(fit_part)
        best = None
        for p in class_penalties:
            model = LatentClassRelevance(k=k, penalty=p).fit(fit_part, start)
            score = log_probability(model, part, val_rows)
            if best is None or score > best[0]:
                best = (score, p)
        fit_class[k], p_class[k] = best
    k_fit = max(k_values, key=lambda k: fit_class[k])
    full_logistic = LogisticRelevance(p_log).fit(part)
    start = _clusters(k_fit, kseed, part, full_logistic).memberships(part)
    model = LatentClassRelevance(k=k_fit, penalty=p_class[k_fit]).fit(part, start)
    return TunedClasses(model, k_fit, p_class[k_fit], p_log, fit_class)


def two_stage_maps(data: Design, fold_of: np.ndarray, encoders: Sequence, split_seeds,
                   kseed: int = 0) -> tuple[list, list[TunedClasses]]:
    """Selection maps of the two-stage estimator, one per fold, for
    :func:`ibstrata.selection.fold_scores`.

    ``encoders[f]`` is the bottleneck fitted without the persons of fold ``f`` (for example
    the encoders of :func:`ibstrata.stratify.crossfit`); the latent class model of fold
    ``f`` is fitted on the persons outside the fold with the memberships that
    ``encoders[f]`` assigns to them, and ``split_seeds[f]`` seeds its inner split. The
    result holds the maps ``("person", MembershipModel)`` and the tuned models.
    """
    maps, tuned = [], []
    for f, encoder in zip(np.unique(fold_of), encoders):
        part = memberships_design(encoder, data.subset(np.flatnonzero(fold_of != f)))
        t = tuned_classes(part, split_seeds[f], kseed)
        maps.append(("person", MembershipModel(encoder, t.model)))
        tuned.append(t)
    return maps, tuned


def aligned_reach_labels(encoders: Sequence, data: Design, fold_of: np.ndarray) -> np.ndarray:
    """Reach regime of every person: the largest reach membership assigned by the encoder
    fitted without the person's fold, with the regimes of every further encoder matched to
    those of the first by the agreement of their memberships over all persons (Hungarian
    assignment on ``sum_i P_0(t | i) P_f(t' | i)``); a regime without a partner gets a
    label of its own, so a label can be missing from a fold."""
    ga = [enc.regime_memberships(data)[0] for enc in encoders]
    maps = [np.arange(ga[0].shape[1])]
    next_label = ga[0].shape[1]
    for g in ga[1:]:
        rows, cols = linear_sum_assignment(-(ga[0].T @ g))
        m = np.full(g.shape[1], -1, dtype=int)
        m[cols] = rows
        for c in np.flatnonzero(m < 0):
            m[c] = next_label
            next_label += 1
        maps.append(m)
    labels = np.empty(data.n, dtype=int)
    for f, g, m in zip(np.unique(fold_of), ga, maps):
        idx = np.flatnonzero(fold_of == f)
        labels[idx] = m[g[idx].argmax(axis=1)]
    return labels


__all__ = [
    "CLASS_PENALTIES",
    "K_VALUES",
    "LOGISTIC_PENALTIES",
    "MembershipModel",
    "TunedClasses",
    "aligned_reach_labels",
    "memberships_design",
    "tuned_classes",
    "two_stage_maps",
]
