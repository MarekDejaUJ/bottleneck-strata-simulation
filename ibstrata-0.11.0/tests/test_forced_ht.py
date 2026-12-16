"""Terms of the forced-treatment arms and the Horvitz-Thompson form of weighted arm means."""

import numpy as np
import pytest

from ibstrata.patterns import term_values
from ibstrata.selection import (
    fitted_terms,
    score_bounds,
    simultaneous_interval,
    stratum_term_bounds,
)
from ibstrata.simulate import make_regime_dgp
from ibstrata.stratify import Design, _fold_labels, pns_terms


def test_forced_terms_are_the_frechet_rows():
    lo, hi = pns_terms()
    flo, fhi = pns_terms(arms="forced")
    assert flo.shape == (2, 8) and fhi.shape == (2, 8)
    assert np.array_equal(flo, lo[:2]) and np.array_equal(fhi, hi[:2])
    with pytest.raises(ValueError):
        pns_terms(arms="choice")


def test_forced_bounds_contain_tian_pearl_bounds():
    dgp = make_regime_dgp(k=3, d_signal=6, d_noise=2, seed=1)
    data, _ = dgp.sample(3000, np.random.default_rng(0))
    q = dgp.exact_relevance(data.features)
    lo, hi = term_values(q, dgp.pi)
    flo, fhi = term_values(q, dgp.pi, arms="forced")
    assert (flo.max(axis=1) <= lo.max(axis=1) + 1e-12).all()
    assert (fhi.min(axis=1) >= hi.min(axis=1) - 1e-12).all()
    i_lo, i_hi = fitted_terms(q, dgp.pi, arms="forced")
    assert set(np.unique(i_lo)) <= {0, 1} and set(np.unique(i_hi)) <= {0, 1}
    tp = simultaneous_interval(data, 0.95, seed=3)
    fr = simultaneous_interval(data, 0.95, seed=3, arms="forced")
    assert fr.lower <= tp.lower + 1e-12 and fr.upper >= tp.upper - 1e-12


def test_horvitz_thompson_equals_hajek_with_exact_arm_shares():
    rng = np.random.default_rng(5)
    n = 600
    pi = np.array([0.25, 0.25, 0.5])
    arm = np.repeat([0, 1, 2], (pi * n).astype(int))
    x = np.where(arm == 2, rng.integers(0, 2, n), arm)
    y = rng.integers(0, 2, n)
    data = Design(arm, x, y, rng.random((n, 2)), m=2, n_y=2, pi=pi)
    w = 1.0 / pi[arm]
    fold_of = np.zeros(n, dtype=int)
    g = np.ones((n, 1))
    hj = stratum_term_bounds(data, g, fold_of, [g], weights=w, adjust=False)
    ht = stratum_term_bounds(data, g, fold_of, [g], weights=w, adjust=False,
                             weighting="horvitz-thompson")
    assert ht.lower == pytest.approx(hj.lower) and ht.upper == pytest.approx(hj.upper)


def test_horvitz_thompson_needs_weights():
    rng = np.random.default_rng(6)
    n = 90
    arm = np.tile([0, 1, 2], n // 3)
    data = Design(arm, np.where(arm == 2, 1, arm), rng.integers(0, 2, n), rng.random((n, 1)),
                  m=2, n_y=2, pi=np.full(3, 1 / 3))
    fold_of = _fold_labels(data, 2, np.random.default_rng(0))
    with pytest.raises(ValueError):
        score_bounds(data, np.zeros(n), np.zeros(n), fold_of, weighting="horvitz-thompson")
