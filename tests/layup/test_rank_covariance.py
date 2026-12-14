"""Rank check and covariance from the scaled weighted Jacobian.

The covariance used to be the inverse of the normal matrix, with no test of the
rank. A fit the data cannot determine then came back with a finite but
indefinite covariance and flag 0. Both engines now take the covariance from a
column-pivoting QR of the weighted Jacobian with each parameter column scaled to
unit norm, and report a converged, rank-deficient fit as flag 11.
"""

import numpy as np
import pytest

from layup import constants
from layup.constants import CONVERGED_FLAGS, FLAG_RANK_DEFICIENT
from layup.orbitfit import FitOutcome, _observations_for_update, orbitfit
from layup.routines import get_ephem, run_bk_native_fit, run_from_vector_with_initial_guess
from layup.utilities.cache_location import default_cache_dir
from layup.utilities.data_processing_utilities import parse_fit_result
from layup.utilities.data_utilities_for_tests import get_test_filepath
from layup.utilities.file_io.CSVReader import CSVDataReader

MU_SUN = 2.9591220828559115e-4  # au^3/day^2


@pytest.fixture(scope="module")
def setup():
    data = CSVDataReader(
        get_test_filepath("1_random_mpc_ADES_provIDs_no_sats_micro.csv"),
        "csv",
        primary_id_column_name="provID",
    ).read_rows()
    data = np.sort(data, order="obsTime", kind="mergesort")
    seed = orbitfit(data, cache_dir=None)
    assert seed[0]["flag"] == 0
    return {
        "data": data,
        "guess": parse_fit_result(seed[0]),
        "ephem": get_ephem(str(default_cache_dir())),
    }


def _obs(rows):
    return _observations_for_update(rows, None)


def _cov(fit):
    return np.array(fit.cov).reshape(6, 6)


def _assert_positive_definite(cov):
    assert np.all(np.isfinite(cov))
    np.testing.assert_allclose(cov, cov.T, rtol=0, atol=1e-12 * np.abs(cov).max())
    # Compare eigenvalues in the correlation matrix, where the units drop out.
    d = np.sqrt(np.diag(cov))
    assert np.all(d > 0)
    assert np.linalg.eigvalsh(cov / np.outer(d, d)).min() > 0


def test_cartesian_full_fit_covariance_is_positive_definite(setup):
    fit = run_from_vector_with_initial_guess(setup["ephem"], setup["guess"], _obs(setup["data"]), 100)
    assert fit.flag == 0
    _assert_positive_definite(_cov(fit))


def test_bk_full_fit_covariance_is_positive_definite(setup):
    fit = run_bk_native_fit(setup["ephem"], setup["guess"], _obs(setup["data"]), MU_SUN)
    assert fit.flag == 0
    _assert_positive_definite(_cov(fit))


def test_cartesian_two_observations_are_rank_deficient(setup):
    # Two positions: 4 rows for 6 parameters. The engine used to return flag 0
    # with an indefinite covariance. (Where the under-determined check, flag 10,
    # is present it takes precedence.)
    fit = run_from_vector_with_initial_guess(setup["ephem"], setup["guess"], _obs(setup["data"][:2]), 100)
    allowed = {FLAG_RANK_DEFICIENT, getattr(constants, "FLAG_UNDERDETERMINED", FLAG_RANK_DEFICIENT)}
    assert fit.flag in allowed


def test_rank_deficient_outcome_columns():
    outcome = FitOutcome.from_flag(FLAG_RANK_DEFICIENT)
    assert FLAG_RANK_DEFICIENT in CONVERGED_FLAGS
    assert outcome.converged and outcome.failed_cov
    assert outcome.as_row(FLAG_RANK_DEFICIENT)[0] == 0  # not accepted
