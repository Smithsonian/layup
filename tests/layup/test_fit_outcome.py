"""Outcome facts are reported side by side, not collapsed into one flag.

`do_fit` marks where a fit gave up -- 3 when no IOD root converged on the primary
interval, 4 when the incremental build-up stopped. Both assignments overwrite
whatever the fitter returned, so a candidate that *converged* and was then
rejected by a post-convergence gate (2 = reduced chi-square above threshold,
6 = degenerate covariance) used to be reported as one that never converged.

Rather than arbitrate between the two facts in a single integer, each is now
reported in its own column. `flag` is unchanged and stays the summary.
"""

import numpy as np
import pytest

import layup.orbitfit as orbitfit
from layup.constants import (
    FLAG_IMPLAUSIBLE_ORBIT,
    FLAG_BUILDUP_FAILED,
    FLAG_CONVERGED,
    FLAG_CSQ_TOO_LARGE,
    FLAG_DEGENERATE_COV,
    FLAG_DID_NOT_CONVERGE,
    FLAG_INCREMENTAL_NO_FULL_OBS,
    FLAG_NO_ROOT_CONVERGED,
    FLAG_NO_SOLUTION,
    FLAG_NOT_ATTEMPTED,
    OUTCOME_COLUMNS,
    STAGE_BUILDUP,
    STAGE_COMPLETE,
    STAGE_INCREMENTAL,
    STAGE_NO_CANDIDATES,
    STAGE_NOT_ATTEMPTED,
    STAGE_PRIMARY,
)
from layup.orbitfit import FitOutcome


class _Fit:
    """Stand-in for the C++ FitResult, carrying only what do_fit reads."""

    def __init__(self, flag, csq=1.0):
        self.flag = flag
        self.csq = csq
        self.ndof = 1
        self.state = [1.0, 0.0, 0.0, 0.0, 0.017, 0.0]
        self.epoch = 2460000.5
        self.cov = [0.0] * 36
        self.method = "test"
        self.niter = 1


def _drive(monkeypatch, flags, n_obs=6):
    """Run do_fit with no real IOD, and `_run_fit` returning `flags` in turn.

    do_fit calls `_run_fit` at up to three points, so the list reads as the
    outcome of each in order: the candidate screen over the primary interval,
    the refit over all observations, then -- only if that refit did not
    converge -- the first segment of the incremental build-up.
    """
    seq = iter(flags)
    monkeypatch.setattr(orbitfit, "_run_fit", lambda *a, **k: _Fit(next(seq)))
    monkeypatch.setattr(orbitfit, "get_iod", lambda name: (lambda obs, s: [_Fit(0)]))
    monkeypatch.setattr(orbitfit, "filter_candidates_by_residual", lambda cands, *a, **k: (list(cands), None))
    monkeypatch.setattr(orbitfit, "get_ephem", lambda *a, **k: None)
    # The observations and fits here are placeholders with no geometry, so the
    # mirrored-orbit check (#613) has nothing to test; it is covered in
    # test_behind_observer.py.
    monkeypatch.setattr(orbitfit, "_behind_observer", lambda *a, **k: False)
    outcome = FitOutcome()
    observations = [object()] * n_obs
    result = orbitfit.do_fit(
        observations, [list(range(n_obs))], cache_dir="/tmp", iod="gauss", outcome=outcome
    )
    return result, outcome


# --------------------------------------------------------------------------
# The collision the separate columns remove
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gate_flag,column", [(FLAG_CSQ_TOO_LARGE, "failed_csq"), (FLAG_DEGENERATE_COV, "failed_cov")]
)
def test_gate_verdict_survives_the_no_root_marker(monkeypatch, gate_flag, column):
    """flag still reports where it stopped; the gate is reported separately."""
    result, outcome = _drive(monkeypatch, [gate_flag] * 3)
    assert result.flag == FLAG_NO_ROOT_CONVERGED, "the summary flag still marks where the fit stopped"
    assert getattr(outcome, column) is True, "the gate verdict is no longer lost"
    assert outcome.converged is True, "flags 2 and 6 are set after convergence"
    assert outcome.stage == STAGE_PRIMARY


@pytest.mark.parametrize(
    "gate_flag,column", [(FLAG_CSQ_TOO_LARGE, "failed_csq"), (FLAG_DEGENERATE_COV, "failed_cov")]
)
def test_gate_verdict_survives_the_buildup_marker(monkeypatch, gate_flag, column):
    """First fit converges, the full-set refit is gated, build-up then fails."""
    result, outcome = _drive(monkeypatch, [FLAG_CONVERGED, gate_flag, gate_flag])
    assert result.flag == FLAG_BUILDUP_FAILED
    assert getattr(outcome, column) is True
    assert outcome.converged is True
    assert outcome.stage == STAGE_BUILDUP


def test_plain_nonconvergence_reports_no_gate(monkeypatch):
    """A fit that never converged must not look like a gated one."""
    result, outcome = _drive(monkeypatch, [FLAG_DID_NOT_CONVERGE] * 3)
    assert result.flag == FLAG_NO_ROOT_CONVERGED
    assert outcome.converged is False
    assert outcome.failed_csq is False and outcome.failed_cov is False
    assert outcome.stage == STAGE_PRIMARY


def test_clean_fit_is_complete_and_ungated(monkeypatch):
    """The screen and the full-set refit both converge, so no build-up runs and
    nothing rejects the result: the summary flag and every column agree."""
    result, outcome = _drive(monkeypatch, [FLAG_CONVERGED] * 3)
    assert result.flag == FLAG_CONVERGED
    assert outcome.converged is True
    assert outcome.stage == STAGE_COMPLETE
    assert not any((outcome.failed_csq, outcome.failed_cov, outcome.failed_physical))


def test_no_iod_candidates_reports_that_stage(monkeypatch):
    """Initial orbit determination returns nothing, so there is no candidate to
    screen: the fit stops before the pipeline starts, and `stage` says which
    point that was rather than leaving it to be inferred from the flag."""
    monkeypatch.setattr(orbitfit, "get_iod", lambda name: (lambda obs, s: []))
    monkeypatch.setattr(orbitfit, "get_ephem", lambda *a, **k: None)
    outcome = FitOutcome()
    result = orbitfit.do_fit([object()] * 6, [list(range(6))], "/tmp", iod="gauss", outcome=outcome)
    assert result.flag == FLAG_NO_SOLUTION
    assert outcome.stage == STAGE_NO_CANDIDATES
    assert outcome.converged is False


# --------------------------------------------------------------------------
# The record itself
# --------------------------------------------------------------------------


def test_outcome_is_optional_so_existing_callers_are_unaffected(monkeypatch):
    """do_fit's contract is unchanged when no record is supplied."""
    seq = iter([0, 0, 0])
    monkeypatch.setattr(orbitfit, "_run_fit", lambda *a, **k: _Fit(next(seq)))
    monkeypatch.setattr(orbitfit, "get_iod", lambda name: (lambda obs, s: [_Fit(0)]))
    monkeypatch.setattr(orbitfit, "filter_candidates_by_residual", lambda cands, *a, **k: (list(cands), None))
    monkeypatch.setattr(orbitfit, "get_ephem", lambda *a, **k: None)
    monkeypatch.setattr(orbitfit, "_behind_observer", lambda *a, **k: False)  # placeholders, see _drive
    result = orbitfit.do_fit([object()] * 6, [list(range(6))], "/tmp", iod="gauss")
    assert result.flag == FLAG_CONVERGED


@pytest.mark.parametrize(
    "flag,converged,stage",
    [
        (FLAG_CONVERGED, True, STAGE_COMPLETE),
        (FLAG_CSQ_TOO_LARGE, True, STAGE_COMPLETE),
        (FLAG_DEGENERATE_COV, True, STAGE_COMPLETE),
        (FLAG_IMPLAUSIBLE_ORBIT, True, STAGE_COMPLETE),
        (FLAG_DID_NOT_CONVERGE, False, STAGE_NOT_ATTEMPTED),
        (FLAG_NO_ROOT_CONVERGED, False, STAGE_PRIMARY),
        (FLAG_BUILDUP_FAILED, False, STAGE_BUILDUP),
        (FLAG_NO_SOLUTION, False, STAGE_NO_CANDIDATES),
        (FLAG_INCREMENTAL_NO_FULL_OBS, False, STAGE_INCREMENTAL),
    ],
)
def test_from_flag_reconstructs_what_the_summary_still_permits(flag, converged, stage):
    """Paths that do not run the staged pipeline -- the sequential update, and a
    fit started from a supplied initial guess -- never observe the intermediate
    state, so the columns are reconstructed from the summary flag alone. Lossy by
    construction: a gate verdict that was overwritten cannot be recovered. This
    pins what each flag value still implies."""
    outcome = FitOutcome.from_flag(flag)
    assert outcome.converged is converged
    assert outcome.stage == stage


def test_as_row_is_ints_in_column_order():
    """The row is written straight into an i1 column per name, so it must be
    plain ints in OUTCOME_COLUMNS order. A bool or a reordering would be stored
    without complaint and silently mislabel every fit."""
    outcome = FitOutcome(converged=True, stage=STAGE_COMPLETE, failed_csq=True)
    row = outcome.as_row(FLAG_CSQ_TOO_LARGE)
    assert len(row) == len(OUTCOME_COLUMNS)
    assert all(isinstance(v, int) for v in row)
    # converged, then rejected on chi-square: accepted is 0 though converged is 1.
    assert row == (0, 1, STAGE_COMPLETE, 1, 0, 0)


# --------------------------------------------------------------------------
# The output schema
# --------------------------------------------------------------------------


def test_columns_respect_the_existing_layout_invariants():
    """Two layouts are already pinned by test_incremental_fit: the fingerprint
    columns are last, and the optional non-grav columns sit immediately before
    them. The outcome columns are unconditional, so they group with the other
    unconditional columns ahead of both."""
    dt = orbitfit._get_result_dtypes("ObjID", [])
    assert dt.names[-2:] == ("obs_hash", "nobs_fit")
    assert set(OUTCOME_COLUMNS) <= set(dt.names)
    assert dt.names.index("flag") < dt.names.index("converged")

    dt_ng = orbitfit._get_result_dtypes("ObjID", ("A2",))
    assert dt_ng.names[-4:] == ("a2", "a2_unc", "obs_hash", "nobs_fit")
    assert dt_ng.names.index("failed_physical") < dt_ng.names.index("a2")


def test_empty_result_reports_not_attempted():
    """A row for an object that was never fit must not read as a failed fit:
    flag is the not-attempted sentinel, and the columns say the same -- not
    converged, no stage reached, no check applied."""
    dt = orbitfit._get_result_dtypes("ObjID", [])
    row = orbitfit.create_empty_result("x", dt)
    assert row["flag"][0] == FLAG_NOT_ATTEMPTED
    assert row["converged"][0] == 0
    assert row["stage"][0] == STAGE_NOT_ATTEMPTED
