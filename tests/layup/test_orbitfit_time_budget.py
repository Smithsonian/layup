"""orbitfit's per-object time budget (issue #606).

#492 added the budget to the worker pool but orbitfit never passed one, so a
fit that never returned held up the whole call. The budget now reaches the pool,
and every abandoned object gets a row with flag 10 instead of vanishing.
"""

import importlib
import sys

import numpy as np
import pytest

from _bk_guards import requires_ephem
from layup.constants import FLAG_TIME_BUDGET_EXCEEDED, NO_CSQ_FLAGS
from layup.orbitfit import _add_abandoned_rows, _get_result_dtypes, create_empty_result, orbitfit
from layup.utilities.data_utilities_for_tests import get_test_filepath
from layup.utilities.file_io.CSVReader import CSVDataReader


def _row(obj, flag=0):
    out = create_empty_result(id=obj, dtypes=_get_result_dtypes("provID"))
    out["flag"] = flag
    return out


def _data(*ids):
    return np.array([(i,) for i in ids], dtype=[("provID", "U16")])


def test_abandoned_objects_get_a_flagged_row():
    fitted = np.concatenate([_row("a"), _row("c")])
    out = _add_abandoned_rows(fitted, _data("a", "b", "b", "c", "d"), "provID", False, False)
    assert list(out["provID"]) == ["a", "c", "b", "d"]
    assert list(out["flag"]) == [0, 0, FLAG_TIME_BUDGET_EXCEEDED, FLAG_TIME_BUDGET_EXCEEDED]
    assert np.all(np.isnan(out["csq"][2:]))
    assert list(out["accepted"][2:]) == [0, 0]


def test_nothing_abandoned_leaves_the_result_alone():
    fitted = np.concatenate([_row("a"), _row("b")])
    out = _add_abandoned_rows(fitted, _data("a", "b"), "provID", False, False)
    assert out is fitted


def test_everything_abandoned_still_has_the_result_schema():
    empty = np.array([], dtype=_get_result_dtypes("provID", ["A2"]))
    out = _add_abandoned_rows(empty, _data("a"), "provID", "A2", False)
    assert out.dtype == empty.dtype
    assert list(out["flag"]) == [FLAG_TIME_BUDGET_EXCEEDED]


def test_the_budget_flag_reports_no_chi_square():
    assert FLAG_TIME_BUDGET_EXCEEDED in NO_CSQ_FLAGS


def test_cli_accepts_the_budget(monkeypatch):
    mod = importlib.import_module("layup_cmdline.orbitfit")
    captured = {}
    monkeypatch.setattr(mod, "execute", lambda args: captured.setdefault("args", args))
    monkeypatch.setattr(sys, "argv", ["layup-orbitfit", "in.csv", "ADES_csv", "--per-object-budget", "30"])
    mod.main()
    assert captured["args"].per_object_budget == 30.0


@requires_ephem
def test_a_budget_too_small_for_any_fit_flags_every_object():
    """End to end: a budget no fit can meet abandons every object, and each one
    comes back flagged rather than missing."""
    path = get_test_filepath("4_random_mpc_ADES_provIDs_no_sats.csv")
    data = CSVDataReader(path, "csv", primary_id_column_name="provID").read_rows()
    ids = list(dict.fromkeys(data["provID"].tolist()))
    out = orbitfit(data, cache_dir=None, num_workers=1, per_object_budget_s=1e-3)
    assert sorted(out["provID"].tolist()) == sorted(ids)
    assert np.all(out["flag"] == FLAG_TIME_BUDGET_EXCEEDED)
