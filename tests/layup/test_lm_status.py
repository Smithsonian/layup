"""A reduced chi-square veto is only meaningful after convergence."""

import numpy as np
import pytest
from _bk_guards import EPHEM_CACHE, requires_ephem

from layup.constants import FLAG_CONVERGED, FLAG_CSQ_TOO_LARGE, FLAG_DID_NOT_CONVERGE, MU_SUN, SPEED_OF_LIGHT
from layup.orbitfit import FitOutcome
from layup.routines import (
    FitResult,
    Observation,
    get_ephem,
    predict_sequence,
    run_bk_native_fit,
    run_from_vector_with_initial_guess,
)

pytestmark = requires_ephem


def _arc(ephem, offset):
    """Each epoch has two observations offset symmetrically about the truth.

    A disagreement within a pair gives a large irreducible chi-square while
    keeping the starting orbit close to the minimum.
    """
    seed = FitResult()
    seed.epoch = 2460000.5
    seed.state = [3.0, 0.0, 0.0, 0.0, 0.0102, 0.001]
    sigma = np.deg2rad(1.0 / 3600)

    def obs(t, ra, dec):
        point = Observation.from_astrometry(
            ra=ra, dec=dec, epoch=t, observer_position=[0.0] * 3, observer_velocity=[0.0] * 3
        )
        point.ra_unc = point.dec_unc = sigma
        return point

    times = seed.epoch + np.linspace(-30.0, 30.0, 12)
    templates = [obs(t, 0.0, 0.0) for t in times]
    pairs = []
    predictions = predict_sequence(ephem, seed, templates, np.zeros((6, 6)))
    for t, prediction in zip(times, predictions, strict=True):
        x, y, z = np.asarray(prediction.rho) / np.linalg.norm(prediction.rho)
        for sign in (-1, 1):
            pairs.append(obs(t, np.arctan2(y, x) + sign * sigma * offset, np.arcsin(z)))
    return seed, pairs


def _assert_outcome(result, flag):
    assert result.flag == flag
    if flag == FLAG_DID_NOT_CONVERGE and hasattr(result, "exit_reason"):
        # LM_EXIT_ITERMAX (5) is distinct from reaching the budget at a minimum (4).
        assert result.exit_reason == 5
    recorded = FitOutcome()
    recorded.record(result)
    for outcome in (recorded, FitOutcome.from_flag(result.flag)):
        assert outcome.converged is (flag != FLAG_DID_NOT_CONVERGE)
        assert outcome.failed_csq is (flag == FLAG_CSQ_TOO_LARGE)
        assert outcome.as_row(result.flag)[0] == int(flag == FLAG_CONVERGED)


@pytest.mark.parametrize("engine", ["cartesian", "bk_native"])
@pytest.mark.parametrize("offset, expected", [(0, FLAG_CONVERGED), (10, FLAG_CSQ_TOO_LARGE)])
def test_converged_quality_gate(engine, offset, expected):
    """Both engines distinguish converged fits with and without excessive residuals."""
    ephem = get_ephem(str(EPHEM_CACHE))
    seed, pairs = _arc(ephem, offset)
    if engine == "bk_native":
        result = run_bk_native_fit(ephem, seed, pairs, MU_SUN)
    else:
        result = run_from_vector_with_initial_guess(ephem, seed, pairs)
    assert result.niter < 100
    assert np.isfinite(result.csq)
    assert (result.csq / result.ndof > 10) == (expected == FLAG_CSQ_TOO_LARGE)
    _assert_outcome(result, expected)


def test_cartesian_exhaustion_precedes_quality_gate():
    """A single step from the displaced seed cannot establish convergence."""
    ephem = get_ephem(str(EPHEM_CACHE))
    seed, pairs = _arc(ephem, 10)
    seed.state = (np.asarray(seed.state) * 1.001).tolist()
    result = run_from_vector_with_initial_guess(ephem, seed, pairs, iter_max=1)
    assert result.niter == 1
    assert np.isfinite(result.csq) and result.csq / result.ndof > 10
    _assert_outcome(result, FLAG_DID_NOT_CONVERGE)


def test_bk_exhaustion_precedes_quality_gate():
    """Force the native BK driver's fixed 100-iteration budget to run out."""
    ephem = get_ephem(str(EPHEM_CACHE))
    # A planar quadrature arc observed from a circular orbit. Generate noiseless
    # directions at 5.2 au and initialize from the same rays at 4 au.
    epoch = 2460000.5
    dt = (np.array([0.0, 2.0, 5.0])[:, None] + np.arange(4) * 0.02).ravel()
    omega = np.sqrt(MU_SUN)
    x, y = np.cos(dt * omega), np.sin(dt * omega)
    sites = np.column_stack((x, y, dt * 0))
    velocities = omega * np.column_stack((-y, x, dt * 0))
    radius = 5.2
    truth = FitResult()
    truth.epoch = epoch
    u = np.array([1.0, np.sqrt(radius**2 - 1.0), 0.0]) / radius
    truth.state = np.r_[radius * u, np.sqrt(MU_SUN / radius) * np.cross([0, 0, 1], u)].tolist()

    def observation(i, ra, dec):
        return Observation.from_astrometry(
            ra=ra, dec=dec, epoch=epoch + dt[i], observer_position=sites[i], observer_velocity=velocities[i]
        )

    templates = [observation(i, 0.0, 0.0) for i in range(len(dt))]
    predictions = predict_sequence(ephem, truth, templates, np.zeros((6, 6)))
    rays = np.array([p.rho for p in predictions])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    obs = []
    for i, (a, b, c) in enumerate(rays):
        point = observation(i, np.arctan2(b, a), np.arcsin(c))
        # Synthetic stress weights. The BK entry point has no iteration-limit
        # argument, so keep the curvature large even as damping increases.
        point.ra_unc = point.dec_unc = 1e-20
        obs.append(point)

    along = np.sum(sites * rays, axis=1)
    ranges = np.sqrt(4.0**2 - 1.0 + along**2) - along
    times = np.column_stack((np.ones(len(dt)), dt - ranges / SPEED_OF_LIGHT))
    positions = sites + rays * ranges[:, None]
    seed = FitResult()
    seed.epoch = epoch
    seed.state = np.linalg.lstsq(times, positions, rcond=None)[0].ravel().tolist()
    result = run_bk_native_fit(ephem, seed, obs, MU_SUN)
    assert result.niter == 100
    assert np.isposinf(result.csq)
    _assert_outcome(result, FLAG_DID_NOT_CONVERGE)
