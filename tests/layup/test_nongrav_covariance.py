"""Uncertainty of predictions from a non-gravitational fit.

A fit that solves for A1/A2/A3 has a joint (6+k)x(6+k) covariance. Saving only
its 6x6 state block (the marginal state covariance) and mapping that alone, as
predict did, leaves out the amplitude variance and its correlation with the
state: the predicted ellipse is then too large inside the observed arc and too
small outside it. On (152563) 1992 BF with A2 fitted the error was up to 2.6x
too large (1985) and 2.7x too small (2100).

These tests pin:
* the fit saves the state-amplitude covariance and the g(r) law;
* predict maps the joint covariance, checked against partials computed
  independently by finite differences;
* a row without the new columns predicts exactly as before;
* propagate applies the fitted non-gravitational force and carries the joint
  covariance, so predicting from a propagated row gives the same ellipse;
* convert keeps the non-gravitational columns, which it used to drop;
* the fit's own g(r) law is used downstream.
"""

from __future__ import annotations

import os

import numpy as np
import numpy.lib.recfunctions as rfn
import pooch
import pytest

from layup.orbitfit import orbitfit
from layup.routines import Observation, get_ephem, numpy_to_eigen, predict_sequence, residuals_at_state
from layup.utilities.data_processing_utilities import (
    GOFR_COLUMNS,
    LayupObservatory,
    get_nongrav_cov_columns,
    parse_fit_result,
)

from test_nongrav_a2 import _build_arc_array  # noqa: E402

CACHE = str(pooch.os_cache("layup"))
_EPHEM = ("linux_p1550p2650.440", "sb441-n16.bsp")
pytestmark = pytest.mark.skipif(
    not all(os.path.exists(os.path.join(CACHE, f)) for f in _EPHEM),
    reason="ASSIST ephemeris not in layup cache; run `layup bootstrap`",
)

MJD_TO_JD = 2400000.5
# Geocentric prediction epochs (UTC dates, used as TDB): one inside the
# 2013-2017 arc, two outside it on either side. All before the 2029 close
# approach of this Apophis-like orbit, across which finite differences fail.
_DATES = ["2015-06-01", "2005-01-01", "2027-01-01"]


@pytest.fixture(scope="module")
def a2_fit():
    data, guess = _build_arc_array()
    row = orbitfit(data, cache_dir=CACHE, initial_guess=guess, fit_nongrav="A2")
    assert int(row["flag"][0]) == 0
    return row


def _geocentric_observations(dates):
    import spiceypy as spice

    from layup.utilities.data_processing_utilities import layup_furnish_spiceypy

    layup_furnish_spiceypy(CACHE)
    pts = np.zeros(len(dates), dtype=[("et", "f8"), ("stn", "U3")])
    pts["et"] = [spice.str2et(d + " 00:00 TDB") for d in dates]
    pts["stn"] = "500"
    op = LayupObservatory(cache_dir=CACHE).obscodes_to_barycentric(pts)
    obs = []
    for k in range(len(dates)):
        o = Observation()
        o.epoch = float(pts["et"][k] / 86400.0 + 2451545.0)
        o.observer_position = [float(op[c][k]) for c in ("x", "y", "z")]
        o.observer_velocity = [float(op[c][k]) for c in ("vx", "vy", "vz")]
        obs.append(o)
    return obs


def _predicted_cov(row, obs):
    fit = parse_fit_result(row, orbit_colm_flag=False)
    res = predict_sequence(get_ephem(CACHE), fit, obs, numpy_to_eigen(list(fit.cov), 6, 6))
    return [np.array(p.obs_cov).reshape(2, 2) for p in res]


def _fd_partials(row, obs):
    """2x7 partials of (RA cos Dec, Dec) w.r.t. (state, A2) per epoch, by central
    differences of predicted directions -- independent of the variational code."""
    fit0 = parse_fit_result(row, orbit_colm_flag=False)
    s0, a0 = np.array(fit0.state), float(fit0.a2)
    cov6 = np.array(list(fit0.cov)).reshape(6, 6)
    steps = list(np.sqrt(np.diag(cov6)) * 1e-2) + [float(row["a2_unc"][0]) * 1e-2]

    def rho(state, a2):
        f = parse_fit_result(row, orbit_colm_flag=False)
        f.state = list(state)
        f.a2 = a2
        return np.array([p.rho for p in predict_sequence(get_ephem(CACHE), f, obs, np.zeros((6, 6)))])

    r0 = rho(s0, a0)
    ra, dec = np.arctan2(r0[:, 1], r0[:, 0]), np.arcsin(r0[:, 2])
    A = np.stack([-np.sin(ra), np.cos(ra), 0 * ra], 1)
    D = np.stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], 1)
    J = np.zeros((len(obs), 2, 7))
    for k, h in enumerate(steps):
        sp, sm, ap, am = s0.copy(), s0.copy(), a0, a0
        if k < 6:
            sp[k] += h
            sm[k] -= h
        else:
            ap += h
            am -= h
        dr = (rho(sp, ap) - rho(sm, am)) / (2 * h)
        J[:, 0, k] = np.einsum("ij,ij->i", A, dr)
        J[:, 1, k] = np.einsum("ij,ij->i", D, dr)
    return J


def _joint_cov(row):
    C = np.zeros((7, 7))
    for i in range(6):
        for j in range(6):
            C[i, j] = float(row[f"cov_{i}_{j}"][0])
        C[i, 6] = C[6, i] = float(row[f"cov_{i}_a2"][0])
    C[6, 6] = float(row["a2_unc"][0]) ** 2
    return C


def test_fit_saves_the_joint_covariance_and_gofr(a2_fit):
    for c in get_nongrav_cov_columns(["A2"]):
        assert c in a2_fit.dtype.names, c
    C = _joint_cov(a2_fit)
    assert np.all(np.isfinite(C))
    assert np.all(np.linalg.eigvalsh(C / np.outer(np.sqrt(np.diag(C)), np.sqrt(np.diag(C)))) > 0)
    corr = C[:6, 6] / np.sqrt(np.diag(C)[:6] * C[6, 6])
    assert np.max(np.abs(corr)) > 0.05, "a multi-year A2 fit is correlated with the state"
    assert [float(a2_fit[c][0]) for c in GOFR_COLUMNS] == [1.0, 2.0, 1.0, 0.0, 1.0]


def test_predict_maps_the_joint_covariance(a2_fit):
    obs = _geocentric_observations(_DATES)
    J = _fd_partials(a2_fit, obs)
    C = _joint_cov(a2_fit)
    for k, M in enumerate(_predicted_cov(a2_fit, obs)):
        expect = J[k] @ C @ J[k].T
        assert np.allclose(M, expect, rtol=2e-3, atol=1e-6 * np.abs(expect).max()), _DATES[k]
        state_only = J[k][:, :6] @ C[:6, :6] @ J[k][:, :6].T
        assert not np.allclose(M, state_only, rtol=1e-2, atol=0.0), "the amplitude terms must matter here"


def test_row_without_the_new_columns_predicts_as_before(a2_fit):
    """Files written before the joint covariance was saved: the 6x6 state
    block alone is mapped, as it always was."""
    old = rfn.drop_fields(a2_fit, get_nongrav_cov_columns(["A2"]), usemask=False)
    obs = _geocentric_observations(_DATES)
    J = _fd_partials(a2_fit, obs)
    C6 = _joint_cov(a2_fit)[:6, :6]
    for k, M in enumerate(_predicted_cov(old, obs)):
        expect = J[k][:, :6] @ C6 @ J[k][:, :6].T
        assert np.allclose(M, expect, rtol=2e-3, atol=1e-6 * np.abs(expect).max()), _DATES[k]


def test_propagate_applies_the_fitted_nongrav_force(a2_fit):
    from layup.propagate import propagate_row

    target = float(a2_fit["epochMJD_TDB"][0]) + 20 * 365.25
    with_a2 = propagate_row(a2_fit, target)
    grav = a2_fit.copy()
    grav["a2"] = 0.0
    without = propagate_row(grav, target)
    dpos_km = 1.495978707e8 * np.linalg.norm(
        [float(with_a2[c][0]) - float(without[c][0]) for c in ("x", "y", "z")]
    )
    assert dpos_km > 100.0, f"A2 moved the 20-year propagation by only {dpos_km:.1f} km"


def test_prediction_from_a_propagated_row_is_unchanged(a2_fit):
    """Propagating the orbit and its joint covariance to a new epoch must not
    change what it predicts: same direction, same ellipse."""
    from layup.propagate import propagate_row

    moved = propagate_row(a2_fit, float(a2_fit["epochMJD_TDB"][0]) + 3000.0)
    assert int(moved["flag"][0]) == 0
    obs = _geocentric_observations(_DATES)
    for M0, M1 in zip(_predicted_cov(a2_fit, obs), _predicted_cov(moved, obs)):
        assert np.allclose(M1, M0, rtol=1e-4, atol=1e-6 * np.abs(M0).max())


def test_convert_keeps_the_nongrav_columns(a2_fit):
    from layup.convert import convert

    data = a2_fit.copy()
    kep = convert(data, "BKEP", cache_dir=CACHE, primary_id_column_name="provID")
    for c in ["a2", "a2_unc"] + get_nongrav_cov_columns(["A2"]):
        assert c in kep.dtype.names, f"convert dropped {c}"
        assert float(kep[c][0]) == float(data[c][0])
    back = convert(kep, "BCART_EQ", cache_dir=CACHE, primary_id_column_name="provID")
    obs = _geocentric_observations(_DATES)
    for M0, M1 in zip(_predicted_cov(a2_fit, obs), _predicted_cov(back, obs)):
        assert np.allclose(M1, M0, rtol=1e-6, atol=1e-6 * np.abs(M0).max())


def test_the_fits_own_gofr_is_used_downstream():
    """A fit with a non-default g(r) saves it, and residuals at the fitted state
    reproduce the fit only with that law (the #522 invariant, for g(r))."""
    data, guess = _build_arc_array()
    gr = [1.0, 2.5, 1.0, 0.0, 1.0]
    row = orbitfit(data, cache_dir=CACHE, initial_guess=guess, fit_nongrav="A2", nongrav_gr=gr)
    assert int(row["flag"][0]) == 0
    assert [float(row[c][0]) for c in GOFR_COLUMNS] == gr

    from test_predict_nongrav import _observations

    obs = _observations(data)

    def worst(r):
        fit = parse_fit_result(r, orbit_colm_flag=False)
        res = residuals_at_state(get_ephem(CACHE), fit, obs, numpy_to_eigen(list(fit.cov), 6, 6))
        return max(max(abs(x[0]), abs(x[1])) for x in res) * 206264.806

    default_law = row.copy()
    for c, v in zip(GOFR_COLUMNS, (1.0, 2.0, 1.0, 0.0, 1.0)):
        default_law[c] = v
    assert worst(row) < 0.5 * worst(default_law), "residuals must use the fit's g(r)"
