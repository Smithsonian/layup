"""Warm starts from a guess far outside the observed arc (fit_epoch option).

A warm start inherits the epoch of its initial guess. When that epoch is far
from the observations the fit is badly conditioned, so with fit_epoch='auto'
Layup fits at the middle observation and propagates the result back.
"""

import numpy as np
import pytest

from layup.orbitfit import orbitfit
from layup.propagate import propagate_row
from layup.utilities.data_utilities_for_tests import get_test_filepath
from layup.utilities.file_io.CSVReader import CSVDataReader

STATE = ("x", "y", "z", "xdot", "ydot", "zdot")


@pytest.fixture(scope="module")
def far_guess():
    data = CSVDataReader(
        get_test_filepath("1_random_mpc_ADES_provIDs_no_sats_micro.csv"),
        "csv",
        primary_id_column_name="provID",
    ).read_rows()
    cold = orbitfit(data, cache_dir=None)
    assert cold[0]["flag"] == 0
    # Move the converged orbit 3000 days past the arc: a catalogue-style epoch.
    target = float(cold[0]["epochMJD_TDB"]) + 3000.0
    guess = propagate_row(cold, target)
    assert guess[0]["flag"] == 0
    return data, cold, guess, target


def _sigma(row):
    return np.sqrt([row[f"cov_{i}_{i}"] for i in range(6)])


@pytest.mark.parametrize("fit_epoch", ["auto", "guess"])
def test_far_warm_start_reports_at_guess_epoch(far_guess, fit_epoch):
    data, cold, guess, target = far_guess
    out = orbitfit(data, cache_dir=None, initial_guess=guess, fit_epoch=fit_epoch)
    r = out[0]
    assert r["flag"] == 0
    assert r["epochMJD_TDB"] == pytest.approx(target, abs=1e-9)
    # Same minimum as the cold fit, carried to the guess epoch.
    d = np.array([r[c] - guess[0][c] for c in STATE])
    assert np.all(np.abs(d) < 1e-3 * _sigma(guess[0]))
    assert r["csq"] == pytest.approx(cold[0]["csq"], rel=1e-6)


def test_auto_moves_the_fit_into_the_arc(far_guess, monkeypatch):
    # The fits run in worker processes, so check the helper directly with a
    # stand-in fitter that records where it was asked to fit.
    from types import SimpleNamespace

    import layup.orbitfit as of
    from layup.routines import get_ephem
    from layup.utilities.cache_location import default_cache_dir
    from layup.utilities.data_processing_utilities import parse_fit_result
    from layup.utilities.datetime_conversions import convert_tdb_date_to_julian_date

    data, cold, guess, target = far_guess
    ephem = get_ephem(str(default_cache_dir()))
    jds = sorted(convert_tdb_date_to_julian_date(data["obsTime"]))
    observations = [SimpleNamespace(epoch=t) for t in jds]
    epochs = []

    def fake_fit(ephem, g, obs, **kw):
        epochs.append(g.epoch)
        return g

    monkeypatch.setattr(of, "run_from_vector_with_initial_guess", fake_fit)
    # Equal chi-square at both epochs: the fit is reported at the guess epoch.
    monkeypatch.setattr(of, "_astrometric_chi2", lambda ephem, fit, obs: 100.0)
    g = parse_fit_result(guess)
    out = of._warm_start_fit(ephem, g, observations, fit_epoch="auto")
    assert epochs == [jds[len(jds) // 2]]  # fitted at the middle observation
    assert out.epoch == pytest.approx(g.epoch, abs=1e-9)  # reported at the guess epoch
    epochs.clear()
    of._warm_start_fit(ephem, g, observations, fit_epoch="guess")
    assert epochs == [g.epoch]


@pytest.mark.parametrize(
    "chi2_at_guess, at_guess_epoch",
    [(100.05, True), (100.2, False), (None, False)],
    ids=["within 1e-3", "beyond 1e-3", "cannot be checked"],
)
def test_epoch_move_needs_matching_chi2(far_guess, monkeypatch, chi2_at_guess, at_guess_epoch):
    # The fit moves to the guess epoch only if the orbit there fits the
    # observations as well as the fit inside the arc (chi-square within 1e-3).
    from types import SimpleNamespace

    import layup.orbitfit as of
    from layup.routines import get_ephem
    from layup.utilities.cache_location import default_cache_dir
    from layup.utilities.data_processing_utilities import parse_fit_result
    from layup.utilities.datetime_conversions import convert_tdb_date_to_julian_date

    data, cold, guess, target = far_guess
    ephem = get_ephem(str(default_cache_dir()))
    jds = sorted(convert_tdb_date_to_julian_date(data["obsTime"]))
    observations = [SimpleNamespace(epoch=t) for t in jds]
    g = parse_fit_result(guess)
    t_arc = jds[len(jds) // 2]

    def fake_chi2(ephem, fit, obs):
        if chi2_at_guess is None:
            return None
        return 100.0 if abs(fit.epoch - t_arc) < 1e-6 else chi2_at_guess

    monkeypatch.setattr(of, "run_from_vector_with_initial_guess", lambda ephem, x, obs, **kw: x)
    monkeypatch.setattr(of, "_astrometric_chi2", fake_chi2)
    out = of._warm_start_fit(ephem, g, observations, fit_epoch="auto")
    expected = g.epoch if at_guess_epoch else t_arc
    assert out.epoch == pytest.approx(expected, abs=1e-9)


def test_astrometric_chi2_matches_the_fit(far_guess):
    # The helper uses the fit's own weights, so on the converged cold fit it
    # reproduces the fitter's chi-square.
    import layup.orbitfit as of
    from layup.routines import get_ephem
    from layup.utilities.cache_location import default_cache_dir
    from layup.utilities.data_processing_utilities import parse_fit_result

    data, cold, guess, target = far_guess
    ephem = get_ephem(str(default_cache_dir()))
    observations = of._observations_for_update(data, None)
    fit = parse_fit_result(cold)
    assert of._astrometric_chi2(ephem, fit, observations) == pytest.approx(cold[0]["csq"], rel=1e-6)


def test_bad_fit_epoch_value(far_guess):
    data, cold, guess, target = far_guess
    with pytest.raises(ValueError, match="fit_epoch"):
        orbitfit(data, cache_dir=None, initial_guess=guess, fit_epoch="middle")


def test_cli_has_fit_epoch_flag():
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "layup_cmdline.orbitfit", "--help"], capture_output=True, text=True
    ).stdout
    assert "--fit-epoch {auto,guess}" in out
