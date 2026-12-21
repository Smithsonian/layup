"""The picker fits deferred close-approach roots with an IAS15 step floor (#606).

A Gauss root sitting essentially at the Earth's position can drive IAS15's step
towards zero even with adaptive mode 2, and then one residual evaluation never
returns: no LM iteration budget can stop it. The picker therefore fits the
deferred roots, and only those, with ``deferred_ias15_min_dt`` in force, and
restores the caller's setting afterwards on every exit path.

Everything the picker calls is stubbed, so no ephemeris is needed.
"""

import pytest

import layup.orbitfit as of
from layup.routines import FitResult, get_ias15_min_dt, set_ias15_min_dt


class _Obs:
    def __init__(self, epoch):
        self.epoch = epoch
        self.observer_position = (1.0, 0.0, 0.0)


class _Cand:
    def __init__(self, name, state):
        self.name = name
        self.state = list(state)
        self.epoch = 0.0


_OBS = [_Obs(float(t)) for t in (0.0, 1.0, 2.0)]
_FAR = _Cand("far", (3.5, 0.0, 0.0, 0.0, 0.0, 0.0))
_CLOSE = _Cand("close", (1.001, 0.0, 0.0, 0.0, 0.0, 0.0))  # on the observer


@pytest.fixture
def picker(monkeypatch):
    """Stub the IOD, prefilter and ephemeris; record (candidate, floor) per fit."""
    calls = []

    def fake_run_fit(ephem, soln, obs, engine, iter_max=100, conv_frac=0.0):
        calls.append((soln.name, get_ias15_min_dt()))
        res = FitResult()
        res.flag = 2  # nothing converges, so every pass runs
        res.csq = 1.0
        return res

    monkeypatch.setattr(of, "get_iod", lambda name: (lambda obs, seq: [_FAR, _CLOSE]))
    monkeypatch.setattr(of, "filter_candidates_by_residual", lambda solns, *a, **k: solns)
    monkeypatch.setattr(of, "get_ephem", lambda cache_dir: None)
    monkeypatch.setattr(of, "_run_fit", fake_run_fit)
    saved = get_ias15_min_dt()
    set_ias15_min_dt(0.0)
    yield calls
    set_ias15_min_dt(saved)


def test_only_deferred_roots_get_the_floor(picker):
    of.do_fit(_OBS, [[0, 1, 2]], cache_dir=None, iod="gauss", deferred_ias15_min_dt=1e-3)
    assert ("far", 0.0) in picker
    assert ("close", 1e-3) in picker
    assert all(floor == (1e-3 if name == "close" else 0.0) for name, floor in picker)
    assert {name for name, _ in picker} == {"far", "close"}


def test_floor_is_restored_after_the_picker(picker):
    of.do_fit(_OBS, [[0, 1, 2]], cache_dir=None, iod="gauss", deferred_ias15_min_dt=1e-3)
    assert get_ias15_min_dt() == 0.0


def test_a_larger_caller_floor_is_kept(picker):
    set_ias15_min_dt(0.01)
    of.do_fit(_OBS, [[0, 1, 2]], cache_dir=None, iod="gauss", deferred_ias15_min_dt=1e-3)
    assert all(floor == 0.01 for _, floor in picker)
    assert get_ias15_min_dt() == 0.01


def test_zero_turns_the_floor_off(picker):
    of.do_fit(_OBS, [[0, 1, 2]], cache_dir=None, iod="gauss", deferred_ias15_min_dt=0.0)
    assert all(floor == 0.0 for _, floor in picker)


def test_floor_is_restored_when_a_fit_raises(picker, monkeypatch):
    def boom(ephem, soln, obs, engine, iter_max=100, conv_frac=0.0):
        if soln.name == "close":
            raise RuntimeError("integrator failure")
        res = FitResult()
        res.flag = 2
        res.csq = 1.0
        return res

    monkeypatch.setattr(of, "_run_fit", boom)
    with pytest.raises(RuntimeError):
        of.do_fit(_OBS, [[0, 1, 2]], cache_dir=None, iod="gauss", deferred_ias15_min_dt=1e-3)
    assert get_ias15_min_dt() == 0.0
