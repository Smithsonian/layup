"""The old-observation chi^2 gate of ``sequential_update``.

The update stands in for the old observations with the prior, i.e. with a
quadratic model of their chi^2 about the prior state. On a short-arc prior that
model can fail badly while the update still moves the state by well under one
prior standard deviation, so the Mahalanobis gate does not fire. The chi^2 gate
evaluates the old observations at the updated state and falls back to a full
refit when their chi^2 exceeds the quadratic prediction.

The fixture is Rubin (X05) astrometry of (158010) 2000 QU109: two nights, 2025
July 1 and 11, as the prior, and the night of July 12 as the new data. With the
gate off, the update converges about 2 sigma (of the full refit) away from the
full refit.
"""

import numpy as np
import pytest
from numpy.lib import recfunctions as rfn

from layup.orbitfit import orbitfit, sequential_update
from layup.utilities.data_processing_utilities import parse_fit_result
from layup.utilities.data_utilities_for_tests import get_test_filepath
from layup.utilities.datetime_conversions import convert_tdb_date_to_julian_date
from layup.utilities.file_io.Obs80Reader import Obs80DataReader


def _cov6(fit):
    return np.array(list(fit.cov)).reshape(6, 6)


def _mahalanobis(a, b, cov):
    dx = np.array(a.state) - np.array(b.state)
    return float(np.sqrt(dx @ np.linalg.solve(cov, dx)))


@pytest.fixture(scope="module")
def arc():
    rows = Obs80DataReader(get_test_filepath("x05_nonlinear_update.obs80")).read_rows()
    rows = rfn.rename_fields(rows, {"ObjID": "provID"})
    jd = np.array([convert_tdb_date_to_julian_date(t) for t in rows["obsTime"]])
    order = np.argsort(jd)
    rows, jd = rows[order], jd[order]
    night = np.concatenate([[0], np.cumsum(np.diff(jd) > 0.5)])
    old, new = rows[night < 2], rows[night == 2]
    prior = orbitfit(old, cache_dir=None)
    assert prior[0]["flag"] == 0, "prior fit did not converge"
    full = orbitfit(rows, cache_dir=None, initial_guess=prior)
    assert full[0]["flag"] == 0, "full refit did not converge"
    return {"all": rows, "new": new, "prior": prior, "full": parse_fit_result(full[0])}


def test_update_without_chi2_gate_misses_full_refit(arc):
    # Documents the failure the gate exists for: accepted by the Mahalanobis gate,
    # but more than one sigma from the full refit.
    seq = sequential_update(
        arc["prior"], arc["new"], cache_dir=None, all_data=arc["all"], max_chi2_excess=None
    )
    assert seq.flag == 0 and seq.method == "sequential_update"
    assert (
        _mahalanobis(seq, parse_fit_result(arc["prior"][0]), _cov6(parse_fit_result(arc["prior"][0]))) < 1.0
    )
    assert _mahalanobis(seq, arc["full"], _cov6(arc["full"])) > 1.0


def test_chi2_gate_falls_back_to_full_refit(arc):
    res = sequential_update(arc["prior"], arc["new"], cache_dir=None, all_data=arc["all"])
    assert res.flag == 0 and res.method == "orbit_fit", "the chi^2 gate should have forced a full refit"
    assert _mahalanobis(res, arc["full"], _cov6(arc["full"])) < 1e-3


def test_chi2_gate_needs_all_data(arc):
    # Without all_data the old observations are unknown, so only the Mahalanobis
    # gate applies and the update is returned as before.
    res = sequential_update(arc["prior"], arc["new"], cache_dir=None, all_data=None)
    assert res.flag == 0 and res.method == "sequential_update"
