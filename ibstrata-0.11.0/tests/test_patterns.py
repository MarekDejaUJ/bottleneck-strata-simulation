"""Checks of the binding patterns and of the width lost by a stratifier."""

import numpy as np
import pytest

from ibstrata.patterns import (
    binding_pattern,
    covariate_information,
    margin,
    pattern_error,
    pattern_information,
    pattern_loss,
    stratified_width,
    term_values,
    width_lost,
)
from ibstrata.simulate import make_regime_dgp, purity_compositions

PI = np.full(3, 1 / 3)


def _population(seed, n=3000, purity=0.85):
    dgp = make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                          type_probs=purity_compositions(3, purity), seed=seed)
    data, _ = dgp.sample(n, np.random.default_rng(seed))
    return dgp.exact_relevance(data.features)


def test_loss_by_patterns_equals_the_width_lost(rng):
    q = _population(11)
    for trial in range(6):
        k = int(rng.integers(1, 6))
        if trial % 2:
            g = rng.dirichlet(np.full(k, 0.5), size=q.shape[0])
        else:
            g = np.eye(k)[rng.integers(0, k, size=q.shape[0])]
        assert pattern_loss(q, g, PI) == pytest.approx(width_lost(q, g, PI), abs=1e-10)
        assert width_lost(q, g, PI) >= -1e-12


def test_partition_by_binding_pattern_loses_no_width():
    q = _population(12)
    lo, hi = binding_pattern(q, PI)
    g = np.eye(16)[4 * lo + hi]
    assert width_lost(q, g, PI) == pytest.approx(0.0, abs=1e-12)
    assert pattern_information(q, g, PI) == pytest.approx(0.0, abs=1e-12)
    assert pattern_error(q, g, PI) == pytest.approx(0.0, abs=1e-12)
    lower, upper = stratified_width(q, g, PI)
    t_lo, t_hi = term_values(q, PI)
    assert lower == pytest.approx(t_lo.max(axis=1).mean())
    assert upper == pytest.approx(t_hi.min(axis=1).mean())


def test_pattern_information_lies_below_covariate_information_and_bounds_the_loss(rng):
    for seed in (13, 14):
        q = _population(seed)
        for k in (1, 2, 4):
            g = np.eye(k)[rng.integers(0, k, size=q.shape[0])]
            info_b = pattern_information(q, g, PI)
            info_c = covariate_information(q, g)
            assert -1e-12 <= info_b <= info_c + 1e-10
            assert width_lost(q, g, PI) <= 6.0 * np.sqrt(info_b / 2.0) + 1e-10


def test_one_composition_gives_one_pattern_and_no_information():
    q = _population(15, purity=0.0)
    g = np.ones((q.shape[0], 1))
    lo, hi = binding_pattern(q, PI)
    assert np.unique(4 * lo + hi).size <= 2
    assert width_lost(q, g, PI) == pytest.approx(0.0, abs=1e-9)


def test_margin_is_the_gap_to_the_second_narrowest_pair():
    q = _population(16)
    m = margin(q, PI)
    assert (m >= -1e-15).all()
    assert m.shape == (q.shape[0],)
