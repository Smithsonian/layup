"""A fit with fewer residual rows than parameters is reported, not accepted.

Degrees of freedom were computed as an unsigned integer, so with two astrometric
observations (4 rows for 6 parameters) rows - npar wrapped to about 1.8e19. The
chi-square check then passed for any chi-square, and the fit came back with flag
0. Such a fit is not determined by the data; it is now reported as flag 10.
"""

import numpy as np
import pytest

from layup.constants import CONVERGED_FLAGS, FLAG_UNDERDETERMINED
from layup.orbitfit import FitOutcome, _observations_for_update, orbitfit
from layup.routines import get_ephem, run_from_vector_with_initial_guess
from layup.utilities.cache_location import default_cache_dir
from layup.utilities.data_processing_utilities import parse_fit_result
from layup.utilities.data_utilities_for_tests import get_test_filepath
from layup.utilities.file_io.CSVReader import CSVDataReader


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


def _fit(setup, rows):
    obs = _observations_for_update(rows, None)
    return run_from_vector_with_initial_guess(setup["ephem"], setup["guess"], obs, 100)


def test_two_observations_are_underdetermined(setup):
    fit = _fit(setup, setup["data"][:2])
    assert fit.ndof == -2
    assert fit.flag == FLAG_UNDERDETERMINED


def test_three_observations_are_not_flagged_underdetermined(setup):
    # Exactly determined (6 rows, 6 parameters): not under-determined, and the
    # chi-square check is skipped rather than dividing by zero.
    data = setup["data"]
    fit = _fit(setup, data[[0, len(data) // 2, len(data) - 1]])
    assert fit.ndof == 0
    assert fit.flag != FLAG_UNDERDETERMINED


def test_underdetermined_outcome_columns():
    outcome = FitOutcome.from_flag(FLAG_UNDERDETERMINED)
    assert FLAG_UNDERDETERMINED in CONVERGED_FLAGS
    assert outcome.converged and outcome.failed_cov
    assert outcome.as_row(FLAG_UNDERDETERMINED)[0] == 0  # not accepted
