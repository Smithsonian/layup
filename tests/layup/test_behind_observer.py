"""Mirrored orbits: IOD seeds and fits behind the observer (#613).

The optical residual is the same at a detection and at its antipode, so a seed
on the far side of the observer can converge, with a good chi-square, on the
mirrored orbit. These tests cover the three places that let one through:
``gauss`` keeping a root with a negative topocentric range, the picker accepting
a converged mirror, and (end to end) ``do_fit`` returning one.

The data are the reproducer of #613: eight Pan-STARRS 1 (F51) detections of
(108889) on 2026-01-13 and -20, from the MPC, with barycentric ICRF observer
positions from DE440 and the MPC site.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from layup import iod
from layup.orbitfit import _behind_observer, _build_sequence, _pick_best_root, do_fit
from layup.constants import SPEED_OF_LIGHT
from layup.routines import Observation, gauss

from _bk_guards import EPHEM_CACHE, requires_ephem

# GM_sun in au^3 / day^2, as in test_gauss.py.
MU_SUN = 0.00029591220828559104

# (jd_tdb, ra_deg, dec_deg, observer x, y, z [au, barycentric ICRF])
# fmt: off
ROWS_108889 = [
    (2461053.842965096, 117.178664, 20.75861, -0.38387413430119804, 0.8269355474488085, 0.35860632005767196),
    (2461053.852704679, 117.176623, 20.759262, -0.38403374046650735, 0.8268758310382667, 0.3585802787646503),
    (2461053.862482457, 117.17455, 20.759907, -0.38419397990471965, 0.8268157056675219, 0.35855412464451275),
    (2461053.872591253, 117.17245, 20.760592, -0.3843596420076128, 0.8267533597810791, 0.35852707379802357),
    (2461060.8010519035, 115.746558, 21.21003, -0.49303037521329096, 0.7778375129682614, 0.33732153323781566),
    (2461060.8097938015, 115.7447, 21.210597, -0.49316530944468845, 0.7777688726617719, 0.3372914955919008),
    (2461060.818507922, 115.742893, 21.211164, -0.4932998357752474, 0.7777003158923358, 0.33726154542729886),
    (2461060.8270345423, 115.741108, 21.21173, -0.49343148152340144, 0.7776331026475902, 0.337232231982413),
]
# fmt: on


def _observations_108889():
    observations = []
    for i, (jd, ra, dec, x, y, z) in enumerate(ROWS_108889):
        o = Observation.from_astrometry_with_id(
            str(i), np.radians(ra), np.radians(dec), jd, [x, y, z], [0.0, 0.0, 0.0]
        )
        o.ra_unc = o.dec_unc = np.radians(1.0 / 3600.0)  # 1 arcsec
        observations.append(o)
    seq = _build_sequence(np.array([row[0] for row in ROWS_108889]))
    return observations, seq


def _topocentric_range(state, epoch, observations):
    """rho_hat . (r - o) at the observation nearest the state's epoch."""
    r = np.asarray(state[:3], dtype=float)
    o = min(observations, key=lambda ob: abs(ob.epoch - epoch))
    rho_hat = np.asarray(o.rho_hat, dtype=float).ravel()
    return float(rho_hat @ (r - np.asarray(o.observer_position, dtype=float).ravel()))


def test_gauss_keeps_no_root_behind_the_observer():
    """On main, Gauss's only root here has a2 = -1.85 au. It must be dropped."""
    observations, seq = _observations_108889()
    roots = iod.get_iod("gauss")(observations, seq) or []
    for root in roots:
        assert _topocentric_range(root.state, root.epoch, observations) > 0.0


def test_gauss_light_time_uses_topocentric_range():
    """The root's epoch is t2 - a2/c, with a2 the range from the observer, not
    t2 - |r2|/c. On detections 0, 2, 4 the root is 1.46 au from the observer and
    2.44 au from the barycentre, so the two differ by 0.0057 day."""
    observations, _ = _observations_108889()
    o1, o2, o3 = observations[0], observations[2], observations[4]
    roots = gauss(MU_SUN, o1, o2, o3, 1.0e-4, SPEED_OF_LIGHT)
    assert roots
    for root in roots:
        r = np.asarray(root.state[:3], dtype=float)
        rng = np.linalg.norm(r - np.asarray(o2.observer_position, dtype=float).ravel())
        assert root.epoch == pytest.approx(o2.epoch - rng / SPEED_OF_LIGHT, abs=1e-9)
        assert root.epoch != pytest.approx(o2.epoch - np.linalg.norm(r) / SPEED_OF_LIGHT, abs=1e-6)


def _fake_obs(epoch, observer, rho_hat):
    return SimpleNamespace(
        epoch=epoch, observer_position=np.asarray(observer, float), rho_hat=np.asarray(rho_hat, float)
    )


def _fake_fit(state, epoch, csq, flag=0):
    return SimpleNamespace(state=list(state), epoch=epoch, csq=csq, flag=flag)


def test_behind_observer_detects_mirror():
    observer = [0.0, 1.0, 0.0]
    obs = [_fake_obs(10.0, observer, [0.0, 1.0, 0.0])]
    in_front = _fake_fit([0.0, 3.0, 0.0, 0.0, 0.0, 0.0], 10.0, 1.0)
    mirror = _fake_fit([0.0, -1.0, 0.0, 0.0, 0.0, 0.0], 10.0, 1.0)
    assert not _behind_observer(in_front, obs)
    assert _behind_observer(mirror, obs)
    assert not _behind_observer(mirror, [])


def test_behind_observer_moves_state_to_nearest_observation():
    """The straight-line move to the nearest observation's epoch is applied."""
    observer = [0.0, 1.0, 0.0]
    obs = [_fake_obs(0.0, observer, [0.0, 1.0, 0.0]), _fake_obs(100.0, observer, [0.0, 1.0, 0.0])]
    # At epoch 90 the object is 0.5 au behind the observer, but it moves 0.1 au/day
    # along +y, so at the nearest observation (t = 100) it is 0.5 au in front.
    fit = _fake_fit([0.0, 0.5, 0.0, 0.0, 0.1, 0.0], 90.0, 1.0)
    assert not _behind_observer(fit, obs)


def test_picker_rejects_converged_mirror():
    observer = [0.0, 1.0, 0.0]
    obs = [_fake_obs(10.0, observer, [0.0, 1.0, 0.0])]
    mirror = _fake_fit([0.0, -1.0, 0.0, 0.0, 0.0, 0.0], 10.0, csq=0.5)
    right = _fake_fit([0.0, 3.0, 0.0, 0.0, 0.0, 0.0], 10.0, csq=2.0)
    assert _pick_best_root([mirror, right], 0.3, obs) is right
    # Only a mirror converged: nothing is picked, so the caller retries.
    assert _pick_best_root([mirror], 0.3, obs) is None
    # Without observations the old behaviour is kept.
    assert _pick_best_root([mirror, right], 0.3) is mirror


@requires_ephem
def test_do_fit_does_not_return_the_mirror():
    """The #613 reproducer: main returns flag 0 with the object 1.9 au behind the
    observer; the BK fallback finds it 2.6 au in front."""
    observations, seq = _observations_108889()
    fit = do_fit(observations, seq, str(EPHEM_CACHE), iod="auto")
    assert fit.flag == 0
    rng = _topocentric_range(fit.state, fit.epoch, observations)
    assert rng == pytest.approx(2.6, abs=0.1)
