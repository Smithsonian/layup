"""Native fit summaries must describe the same iterate as the returned state."""

import numpy as np
import pytest
from _bk_guards import EPHEM_CACHE, requires_ephem

from layup.constants import MU_SUN
from layup.routines import (
    FitResult,
    Observation,
    bk_choose_fiducial,
    cartesian_to_bk,
    dcart_dbk,
    get_ephem,
    predict_sequence,
    residuals_at_state,
    run_bk_native_fit,
    run_from_vector_with_initial_guess,
    sigma_gdot_sq,
)

pytestmark = requires_ephem


def _optical_arc(*, clustered=False):
    """Noiseless optical positions from a moving observer with unequal axis weights."""
    ephem = get_ephem(str(EPHEM_CACHE))
    truth = FitResult()
    truth.epoch = 2460000.5
    truth.state = [1.0, 3.9, 0.4, -0.008, 0.002, 0.0015]
    if clustered:
        # Sparse cadence and a larger range offset expose stale curvature
        # even when the solver returns flag 0 and a consistent objective.
        times = (np.array([0, 2, 5])[:, None] + np.arange(4) * 0.02).ravel()
    else:
        times = np.linspace(-6, 6, 13)
    omega = np.sqrt(MU_SUN)

    def observation(t, ra, dec):
        x, y = np.cos(omega * t), np.sin(omega * t)
        return Observation.from_astrometry(
            ra=ra,
            dec=dec,
            epoch=truth.epoch + t,
            observer_position=[x, y, 0.0],
            observer_velocity=[-omega * y, omega * x, 0.0],
        )

    templates = [observation(t, 0.0, 0.0) for t in times]
    predictions = predict_sequence(ephem, truth, templates, np.zeros((6, 6)))
    obs = []
    for t, pred in zip(times, predictions, strict=True):
        x, y, z = pred.rho
        point = observation(t, np.arctan2(y, x), np.arctan2(z, np.hypot(x, y)))
        point.ra_unc = np.deg2rad(0.15 / 3600)
        point.dec_unc = np.deg2rad(0.25 / 3600)
        obs.append(point)
    seed = FitResult()
    seed.epoch = truth.epoch
    seed.state = [1.0, 3.75 if clustered else 3.86, 0.396, -0.008, 0.002, 0.0015]
    return ephem, seed, obs


@pytest.mark.parametrize(
    "engine, clustered",
    [("cartesian", False), ("bk_native", False), ("bk_native", True)],
)
def test_objective_and_covariance_at_returned_state(engine, clustered):
    """Check the cost and inverse curvature without assuming a unique orbit."""
    ephem, seed, obs = _optical_arc(clustered=clustered)
    if engine == "bk_native":
        result = run_bk_native_fit(ephem, seed, obs, MU_SUN)
    else:
        result = run_from_vector_with_initial_guess(ephem, seed, obs)
    assert result.flag == 0

    # Recompute both quantities at result.state. For covariance C and undamped
    # normal matrix H, tr(H C) = 6. The data part is tr(W B C B^T), available
    # directly from each observation's mapped covariance without differencing.
    cov = np.asarray(result.cov).reshape(6, 6)
    mapped = np.array(residuals_at_state(ephem, result, obs, cov))
    sigma = np.array([[o.ra_unc, o.dec_unc] for o in obs])
    objective = np.sum((mapped[:, :2] / sigma) ** 2)
    trace = np.sum(mapped[:, [2, 4]] / sigma**2)

    if engine == "bk_native":
        # The prior variance is fixed at the seed. Evaluate its value and
        # Cartesian derivative at the fitted state.
        fid = bk_choose_fiducial([o.rho_hat for o in obs])
        var = sigma_gdot_sq(cartesian_to_bk(np.asarray(seed.state), fid), MU_SUN)
        assert 0 < var < np.inf
        final = cartesian_to_bk(np.asarray(result.state), fid)
        gdot_row = np.linalg.inv(dcart_dbk(final, fid))[5]
        objective += final.gdot**2 / var
        trace += gdot_row @ cov @ gdot_row / var

    assert result.csq == pytest.approx(objective, rel=1e-9, abs=1e-9)
    assert trace == pytest.approx(6.0, abs=1e-4)


def test_cartesian_objective_at_iteration_limit():
    """A one-iteration screen must not report the cost of an unevaluated state."""
    ephem, seed, obs = _optical_arc()
    result = run_from_vector_with_initial_guess(ephem, seed, obs, iter_max=1)
    assert result.niter == 1
    assert result.flag != 0
    mapped = np.array(residuals_at_state(ephem, result, obs, np.zeros((6, 6))))
    sigma = np.array([[o.ra_unc, o.dec_unc] for o in obs])
    assert result.csq == pytest.approx(np.sum((mapped[:, :2] / sigma) ** 2), rel=1e-9)
