"""orbitfit with an initial-guess file that lacks, or repeats, an object's row.

A missing row used to raise ValueError and stop the whole run. The common case
is an object that is new since the guess file was written. It is now fitted
from scratch, as an object whose guess row comes from a failed fit already was.
Repeated rows used to fail with "truth value of an array is ambiguous"; the
first converged row is now used.
"""

import logging

import numpy as np
import pytest

from layup.orbitfit import orbitfit
from layup.utilities.data_utilities_for_tests import get_test_filepath
from layup.utilities.file_io.CSVReader import CSVDataReader


@pytest.fixture(scope="module")
def micro_fit():
    """A single-object micro fixture and its cold fit."""
    data = CSVDataReader(
        get_test_filepath("1_random_mpc_ADES_provIDs_no_sats_micro.csv"),
        "csv",
        primary_id_column_name="provID",
    ).read_rows()
    cold = orbitfit(data, cache_dir=None)
    assert cold[0]["flag"] == 0
    return data, cold


def test_object_missing_from_guess_file_is_fitted_from_scratch(micro_fit):
    data, cold = micro_fit
    other = cold.copy()
    other["provID"][0] = "not_this_object"
    out = orbitfit(data, cache_dir=None, initial_guess=other)
    assert len(out) == 1 and out[0]["provID"] == cold[0]["provID"]
    assert out[0]["flag"] == 0
    dstate = max(abs(out[0][c] - cold[0][c]) for c in ("x", "y", "z", "xdot", "ydot", "zdot"))
    assert dstate < 1e-6, "the from-scratch fit should match the cold fit"


def test_repeated_guess_rows_use_the_first_converged_one(micro_fit):
    data, cold = micro_fit
    # skip_unchanged returns the chosen guess row verbatim (its fingerprint
    # matches the observations), so the output shows which row was chosen.
    failed = cold.copy()
    failed["flag"][0] = 3
    first_ok = cold.copy()
    first_ok["x"][0] += 111.0
    second_ok = cold.copy()
    second_ok["x"][0] += 222.0
    guesses = np.concatenate([failed, first_ok, second_ok])
    out = orbitfit(data, cache_dir=None, initial_guess=guesses, skip_unchanged=True)
    assert len(out) == 1
    assert out[0]["x"] == first_ok["x"][0], "the first converged row should be chosen"


def test_repeated_guess_rows_all_failed_fall_back_to_iod(micro_fit):
    data, cold = micro_fit
    failed = cold.copy()
    failed["flag"][0] = 3
    out = orbitfit(data, cache_dir=None, initial_guess=np.concatenate([failed, failed]))
    assert len(out) == 1 and out[0]["flag"] == 0


def test_prior_rows_by_id_prefers_the_first_converged_row():
    from layup.orbitfit import _prior_rows_by_id

    dt = np.dtype([("provID", "O"), ("flag", "i4"), ("x", "f8")])
    rows = np.array(
        [("a", 3, 1.0), ("a", 0, 2.0), ("a", 0, 3.0), ("b", 3, 4.0), ("b", 2, 5.0), ("c", 0, 6.0)], dtype=dt
    )
    by_id = _prior_rows_by_id(rows, "provID")
    assert {k: v["x"] for k, v in by_id.items()} == {"a": 2.0, "b": 4.0, "c": 6.0}
