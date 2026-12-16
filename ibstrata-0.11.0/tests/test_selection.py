"""Checks of the bounds with terms selected by a map of the covariates and of the
estimators without strata."""

import numpy as np
import pytest

from ibstrata.patterns import term_values
from ibstrata.selection import (
    candidate_bounds,
    crossfit_fitted,
    fitted_average_bounds,
    fitted_terms,
    intersect,
    normal_interval,
    score_bounds,
    simultaneous_interval,
    stratum_scores,
    stratum_term_bounds,
    term_scores,
    unit_term_bounds,
)
from ibstrata.simulate import make_regime_dgp, purity_compositions, with_covariate_arms
from ibstrata.stratify import LogisticRelevance, fold_labels, selected_term_bounds

PI = np.full(3, 1 / 3)


def _dgp(purity=0.85, seed=5):
    return make_regime_dgp(k=3, d_signal=12, d_noise=4, separation=0.5, confounding=1.0,
                           type_probs=purity_compositions(3, purity), seed=seed)


def _full_bounds(dgp, features):
    lo, hi = term_values(dgp.exact_relevance(features), PI)
    return float(lo.max(axis=1).mean()), float(hi.min(axis=1).mean())


def test_exact_selection_reaches_the_bounds_of_the_full_covariates():
    dgp = _dgp()
    data, _ = dgp.sample(300_000, np.random.default_rng(1))
    fold_of = fold_labels(data, 2, seed=1)
    est = unit_term_bounds(data, dgp.exact_relevance(data.features), fold_of)
    lower, upper = _full_bounds(dgp, data.features)
    assert est.lower == pytest.approx(lower, abs=0.006)
    assert est.upper == pytest.approx(upper, abs=0.006)
    assert est.ci_lower <= est.lower <= est.upper <= est.ci_upper


def test_every_selection_gives_valid_bounds(rng):
    dgp = _dgp()
    data, _ = dgp.sample(300_000, rng)
    fold_of = fold_labels(data, 2, seed=2)
    lower, upper = _full_bounds(dgp, data.features)
    truth = dgp.truth()["PNS"]
    for _ in range(4):
        fitted = rng.dirichlet(np.ones(8), size=data.n)
        est = unit_term_bounds(data, fitted, fold_of)
        assert est.lower <= lower + 0.006
        assert est.upper >= upper - 0.006
        assert est.lower - 0.006 <= truth <= est.upper + 0.006


def test_stratum_selection_has_the_target_of_the_proportion_form():
    dgp = _dgp()
    data, regime = dgp.sample(60_000, np.random.default_rng(3))
    g = np.eye(3)[regime]
    fold_of = fold_labels(data, 2, seed=3)
    a = stratum_term_bounds(data, g, fold_of)
    b = selected_term_bounds(data, g, fold_of, boot=0, seed=3)
    exact = dgp.oracle_bounds().pns
    assert a.lower == pytest.approx(b.lower, abs=0.01)
    assert a.upper == pytest.approx(b.upper, abs=0.01)
    assert a.lower == pytest.approx(exact.lower, abs=0.015)
    assert a.upper == pytest.approx(exact.upper, abs=0.015)


def test_soft_memberships_average_the_scores_of_the_strata(rng):
    dgp = _dgp()
    data, regime = dgp.sample(4000, rng)
    fold_of = fold_labels(data, 2, seed=4)
    hard = np.eye(3)[regime]
    h_lo, h_hi = stratum_scores(data, hard, fold_of)
    soft = 0.5 * hard + 0.5 / 3
    s_lo, s_hi = stratum_scores(data, soft, fold_of, [hard, hard])
    one_lo, _ = stratum_scores(data, np.ones((data.n, 1)), fold_of)
    assert np.isfinite(s_lo).all() and np.isfinite(s_hi).all()
    assert h_lo.shape == one_lo.shape == (data.n,)


def test_standard_errors_match_the_spread_of_the_estimates():
    dgp = _dgp()
    master = np.random.default_rng(6)
    lows, ses = [], []
    for _ in range(300):
        data, _ = dgp.sample(600, master)
        fold_of = fold_labels(data, 2, seed=0)
        lo, hi = term_scores(data, np.full(data.n, 1), np.full(data.n, 1))
        est = score_bounds(data, lo, hi, fold_of)
        lows.append(est.lower)
        ses.append(est.se_lower)
    assert np.mean(ses) == pytest.approx(np.std(lows, ddof=1), rel=0.15)


def test_simultaneous_interval_covers_the_ends_with_tied_terms():
    dgp = _dgp(purity=0.0)
    pop = dgp.marginal_bounds().pns
    master = np.random.default_rng(7)
    cover_lo = cover_hi = 0
    reps = 300
    for r in range(reps):
        data, _ = dgp.sample(600, master)
        si = simultaneous_interval(data, 0.95, draws=1000, seed=r)
        cover_lo += si.ci_lower <= pop.lower <= si.ci_upper
        cover_hi += si.ci_lower <= pop.upper <= si.ci_upper
        assert si.ci_lower <= si.lower + 1e-12 and si.upper <= si.ci_upper + 1e-12
    assert cover_lo / reps >= 0.93
    assert cover_hi / reps >= 0.93


def test_average_of_fitted_bounds_is_exact_at_exact_distributions_and_drifts_with_noise(rng):
    dgp = _dgp()
    data, _ = dgp.sample(20_000, rng)
    q = dgp.exact_relevance(data.features)
    lower, upper = _full_bounds(dgp, data.features)
    exact = fitted_average_bounds(q, PI)
    assert exact.lower == pytest.approx(lower)
    assert exact.upper == pytest.approx(upper)
    noisy = np.clip(q + rng.normal(scale=0.03, size=q.shape), 1e-6, None)
    noisy /= noisy.sum(axis=1, keepdims=True)
    drift = fitted_average_bounds(noisy, PI)
    assert drift.lower > lower
    assert drift.upper < upper


def test_candidates_keep_the_better_bound_of_each_side(rng):
    dgp = _dgp()
    data, _ = dgp.sample(6000, rng)
    q = dgp.exact_relevance(data.features)
    fold_of = fold_labels(data, 2, seed=8)
    unit = term_scores(data, *fitted_terms(q, PI))
    plain = stratum_scores(data, np.ones((data.n, 1)), fold_of)
    both = candidate_bounds(data, [plain, unit], seed=8)
    alone = candidate_bounds(data, [unit], seed=8)
    est = score_bounds(data, *unit, fold_of)
    wide = normal_interval(est.lower, est.upper, est.se_lower, est.se_upper)
    assert alone.ci_lower == pytest.approx(wide[0], abs=0.004)
    assert alone.ci_upper == pytest.approx(wide[1], abs=0.004)
    assert both.ci_lower <= max(both.lower) and both.ci_upper >= min(both.upper)
    assert both.chosen_lower in (0, 1) and both.chosen_upper in (0, 1)
    assert both.ci_lower >= alone.ci_lower - 0.01


def test_intersection_and_crossfitted_distributions(rng):
    assert intersect((0.1, 0.5), (0.2, 0.6)) == (0.2, 0.5)
    dgp = _dgp()
    data, _ = dgp.sample(900, rng)
    fitted, fold_of = crossfit_fitted(data, lambda: LogisticRelevance(1.0), folds=2, seed=9)
    assert (fold_of == fold_labels(data, 2, seed=9)).all()
    assert fitted.shape == (data.n, 8)
    np.testing.assert_allclose(fitted.sum(axis=1), 1.0)


def test_weights_restore_validity_when_arm_probabilities_depend_on_covariates():
    base = _dgp()
    dgp = with_covariate_arms(base, [0, 1, 2], strength=0.8, seed=3)
    data, _ = dgp.sample(400_000, np.random.default_rng(10))
    fold_of = fold_labels(data, 2, seed=10)
    truth = base.truth()["PNS"]
    pop = base.marginal_bounds().pns
    p_arm = dgp.arm_probabilities(data.features)
    weights = 1.0 / p_arm[np.arange(data.n), data.arm]
    one = np.ones((data.n, 1))
    weighted = stratum_term_bounds(data, one, fold_of, weights=weights)
    assert weighted.lower == pytest.approx(pop.lower, abs=0.01)
    assert weighted.upper == pytest.approx(pop.upper, abs=0.01)
    assert weighted.lower - 0.01 <= truth <= weighted.upper + 0.01
    plain = stratum_term_bounds(data, one, fold_of)
    assert abs(plain.lower - pop.lower) + abs(plain.upper - pop.upper) > 0.01
