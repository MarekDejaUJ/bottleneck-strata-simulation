"""Choices inside the fitting sample.

A selection map sends the covariates of a person to one lower and one upper term of the
bounds. Every map that is fixed without the persons of a fold gives valid bounds on the
fold, so the first stage and the form of the map can be chosen freely from the persons
outside the fold. The module holds the two criteria of the choice. The predictive fit of a
relevance model, the mean log probability of the observed cells of persons the model was
fitted without, chooses among first stages (:func:`log_probability`, :func:`tune_model`,
:class:`TunedRelevance`). The gain in the width of the bounds against one pair of terms
chooses the number of strata or classes and the family of the map
(:func:`ibstrata.strata.strata_gains`, :func:`person_gains`, :func:`map_gains`,
:func:`choose_family`). :func:`inner_split` gives the split that all criteria share.

The gain is an estimate of the width of the bounds of a map and leaves the sampling error
of the selected map aside; a map with narrower bounds can come with a longer interval.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field

import numpy as np

from .selection import (
    _arm_mean,
    _unit_weights,
    fitted_terms,
    fold_scores,
    stratum_scores,
    term_scores,
)
from .strata import choose_strata
from .stratify import Design, _fold_labels


def inner_split(data: Design, seed: int | np.random.SeedSequence = 0) -> np.ndarray:
    """Inner split of the fitting persons into two halves within the design arms.

    The function returns one label per person: 0 for the half that candidates are fitted
    on and 1 for the half that candidates are judged on. :func:`tune_model`,
    :func:`person_gains`, :func:`map_gains` and :func:`ibstrata.strata.strata_gains` use
    the split of the same ``seed``.

    ``data`` holds the fitting persons.
    """
    return _fold_labels(data, 2, np.random.default_rng(seed))


def log_probability(model: object, data: Design, rows: np.ndarray | None = None) -> float:
    """Mean log probability that a relevance model gives the observed cell of a person,
    given the design arm and the covariates, among ``rows`` (all persons by default).

    ``model`` is a fitted relevance model with ``predict`` and ``data`` holds the persons.
    """
    idx = np.arange(data.n) if rows is None else np.asarray(rows)
    q = np.asarray(model.predict(data))[idx, data.cell()[idx]]
    p = q / np.asarray(data.pi, dtype=float)[data.arm[idx]]
    return float(np.log(np.clip(p, 1e-300, None)).mean())


def tune_model(data: Design, candidates: Mapping[Hashable, Callable[[], object]],
               seed: int = 0) -> tuple[Hashable, dict[Hashable, float]]:
    """Choose a relevance model by its predictive fit on an inner split.

    The persons are split into two halves within the design arms, the split of
    :func:`ibstrata.strata.strata_gains` with the same ``seed``. Every candidate, a
    function that returns a new model with ``fit(data)`` and ``predict(data)``, is fitted
    on the first half and scored by :func:`log_probability` on the second half. The
    function returns the key of the best candidate, the first one among equals, and the
    scores of all candidates."""
    if not candidates:
        raise ValueError("at least one candidate is needed")
    inner = inner_split(data, seed)
    fit_part = data.subset(np.flatnonzero(inner == 0))
    val_rows = np.flatnonzero(inner == 1)
    scores = {key: log_probability(make().fit(fit_part), data, val_rows)
              for key, make in candidates.items()}
    best = max(scores, key=lambda key: scores[key])
    return best, scores


@dataclass
class TunedRelevance:
    """Relevance model chosen among candidates by the predictive fit on an inner split.

    ``candidates`` maps a key, such as a penalty, to a function that returns a new model.
    ``fit`` chooses the key with :func:`tune_model` and fits the model of the key on all
    persons; the choice reads the fitting persons only, so a cross-fitted model of the
    class is fitted out of fold like any other. ``key_`` and ``scores_`` record the
    choice.

    ``seed`` seeds the inner split and ``model_`` holds the chosen model fitted on all
    persons.
    """

    candidates: Mapping[Hashable, Callable[[], object]]
    seed: int = 0
    key_: Hashable | None = None
    scores_: dict = field(default_factory=dict)
    model_: object | None = None

    def fit(self, data: Design) -> TunedRelevance:
        """Choose the candidate by the predictive fit on an inner split of ``data`` and
        fit the chosen candidate on all persons of ``data``."""
        self.key_, self.scores_ = tune_model(data, self.candidates, self.seed)
        self.model_ = self.candidates[self.key_]().fit(data)
        return self

    def predict(self, data: Design) -> np.ndarray:
        """Fitted distributions of the chosen model for the persons of ``data``."""
        return self.model_.predict(data)

    def memberships(self, data: Design) -> np.ndarray:
        """Memberships of the chosen model, for models whose classes serve as strata.

        ``data`` holds the persons to assign.
        """
        return self.model_.memberships(data)


def person_gains(data: Design, models: Mapping[Hashable, Callable[[], object]],
                 seed: int = 0, shrink: float = 20.0, weights: np.ndarray | None = None,
                 x: int = 1, y: int = 1) -> dict[Hashable, tuple[float, float]]:
    """Gain in the width of the bounds with the terms of every person selected at a
    fitted distribution, against one pair of terms, measured inside ``data``.

    The inner split and the reference are those of :func:`ibstrata.strata.strata_gains`:
    every model is fitted on the first half, the terms of the persons of the second half
    are selected at their fitted distributions, and the width of the selected terms is
    compared with the width of one pair of terms selected on the first half. The gain is
    the mean paired difference of the two widths, as a sum over the design arms, and comes
    with its standard error.

    ``models`` maps a key to a function returning a new relevance model, and ``seed``
    seeds the inner split. ``shrink``, ``weights``, ``x`` and ``y`` are the arguments of
    :func:`ibstrata.selection.stratum_scores`. The result maps every key to the gain and
    the standard error.
    """
    inner = inner_split(data, seed)
    fit_part = data.subset(np.flatnonzero(inner == 0))
    val_rows = np.flatnonzero(inner == 1)
    w = _unit_weights(data, weights)
    one = np.ones((data.n, 1))
    b_lo, b_hi = stratum_scores(data, one, 1 - inner, [one, one], shrink, weights, x, y)
    out = {}
    for key, make in models.items():
        fitted = make().fit(fit_part).predict(data)
        i_lo, i_hi = fitted_terms(fitted, data.pi, x, y)
        h_lo, h_hi = term_scores(data, i_lo, i_hi, x, y)
        value, influence = _arm_mean(data, (b_hi - b_lo) - (h_hi - h_lo), w, val_rows)
        out[key] = (float(value), float(np.sqrt((influence ** 2).sum()) / val_rows.size))
    return out


def map_gains(data: Design, inner: np.ndarray,
              maps: Mapping[Hashable, tuple[str, object] | None], shrink: float = 20.0,
              weights: np.ndarray | None = None, x: int = 1, y: int = 1
              ) -> dict[Hashable, tuple[float, float]]:
    """Gain in the width of the bounds of fitted selection maps against one pair of
    terms, on the second half of an inner split.

    ``inner`` holds the labels of :func:`inner_split`. ``maps[key]`` is a selection map in
    the form of :func:`ibstrata.selection.fold_scores`, fitted on the persons with the
    label 0: ``("strata", encoder)``, ``("person", model)`` or ``None`` for one pair of
    terms. The terms of strata and the one pair of terms of the reference are selected
    from the proportions of the persons with the label 0. The gain of a map is the mean
    paired difference between the width of the reference and the width of the map among
    the persons with the label 1, as a sum over the design arms, and comes with its
    standard error. The function measures maps that are already fitted, so one fit of a
    relevance model serves the choice of its penalty, of the number of strata and of the
    family.

    ``data`` holds the fitting persons; ``shrink``, ``weights``, ``x`` and ``y`` are the
    arguments of :func:`ibstrata.selection.fold_scores`. The result maps every key to
    the gain and the standard error.
    """
    inner = np.asarray(inner)
    val_rows = np.flatnonzero(inner == 1)
    w = _unit_weights(data, weights)
    fold_of = 1 - inner
    b_lo, b_hi, _, _ = fold_scores(data, fold_of, [None, None], shrink, weights, x, y)
    out = {}
    for key, fitted_map in maps.items():
        h_lo, h_hi, _, _ = fold_scores(data, fold_of, [fitted_map, None], shrink, weights, x, y)
        value, influence = _arm_mean(data, (b_hi - b_lo) - (h_hi - h_lo), w, val_rows)
        out[key] = (float(value), float(np.sqrt((influence ** 2).sum()) / val_rows.size))
    return out


def choose_family(gains: Mapping[Hashable, Mapping[int, tuple[float, float]]],
                  threshold: float = 0.0) -> tuple[Hashable | None, dict[Hashable, int]]:
    """Family of selection maps with the largest gain.

    ``gains[family][k]`` is the gain of the family with ``k`` strata or classes and its
    standard error. Within every family :func:`ibstrata.strata.choose_strata` gives the
    number. The function returns the family whose gain at its number is the largest, the
    first one among equals, and the numbers of all families; the family is ``None`` when
    no family has a positive gain, the case of one pair of terms for all persons.

    ``threshold`` passes to :func:`ibstrata.strata.choose_strata`.
    """
    number = {family: choose_strata(dict(g), threshold) for family, g in gains.items()}
    value = {family: (gains[family][k][0] if k > 1 else 0.0) for family, k in number.items()}
    if not value:
        return None, number
    best = max(value, key=lambda family: value[family])
    return (best if value[best] > 0.0 else None), number


__all__ = [
    "TunedRelevance",
    "choose_family",
    "inner_split",
    "log_probability",
    "map_gains",
    "person_gains",
    "tune_model",
]
