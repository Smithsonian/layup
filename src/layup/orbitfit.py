import hashlib
import logging
import os
import re
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import spiceypy as spice

from numpy.lib import recfunctions as rfn

from layup.routines import (
    FitResult,
    Observation,
    gauss,
    get_ephem,
    residuals_at_state,
    run_bk_iod,
    run_bk_native_fit,
    propagate_state,
    residuals_at_state,
    run_from_vector_with_initial_guess,
    run_sequential_update,
)

try:
    from layup.routines import (
        get_ias15_adaptive_mode,
        set_ias15_adaptive_mode,
    )
except ImportError:  # extension not rebuilt yet
    get_ias15_adaptive_mode = lambda: -1
    set_ias15_adaptive_mode = lambda m: None
# MU_SUN (= heliocentric GM = k^2) is used by the BK-native fit for the
# bound-orbit energy prior on gdot; SPEED_OF_LIGHT (au/day) by the radar ingest.
from layup.constants import (
    CONVERGED_FLAGS,
    CXX_GATE_FLAGS,
    FLAG_BUILDUP_FAILED,
    FLAG_CONVERGED,
    FLAG_CSQ_TOO_LARGE,
    FLAG_DEGENERATE_COV,
    FLAG_IMPLAUSIBLE_ORBIT,
    FLAG_UNDERDETERMINED,
    FLAG_RANK_DEFICIENT,
    FLAG_INCREMENTAL_NO_FULL_OBS,
    FLAG_NO_ROOT_CONVERGED,
    FLAG_NO_SOLUTION,
    FLAG_NOT_ATTEMPTED,
    FLAG_PRIOR_NOT_POSITIVE_DEFINITE,
    KM_S_IN_AU_PER_DAY,
    MAX_EXCESS_SPEED_KM_S,
    MU_SUN,
    NO_CSQ_FLAGS,
    OUTCOME_COLUMNS,
    SPEED_OF_LIGHT,
    STAGE_BUILDUP,
    STAGE_COMPLETE,
    STAGE_INCREMENTAL,
    STAGE_NO_CANDIDATES,
    STAGE_NOT_ATTEMPTED,
    STAGE_PRIMARY,
)


def _implausible_excess_speed(state) -> bool:
    """True when a converged state's hyperbolic excess speed is impossibly large.

    ``state`` is the barycentric equatorial state (au, au/day). Using barycentric
    coordinates and the Sun's mass rather than the solar system's are both far
    below the threshold that matters here.
    """
    pos = np.asarray(state[:3], dtype=float)
    vel = np.asarray(state[3:6], dtype=float)
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))):
        return False  # a NaN state is already reported by the convergence flag
    r = float(np.linalg.norm(pos))
    if not r > 0:
        return False
    energy = 0.5 * float(np.dot(vel, vel)) - MU_SUN / r
    if not energy > 0:
        return False  # bound, or exactly parabolic
    # bool(), not the numpy scalar the comparison yields: the annotation says
    # bool, and the value is written to an integer output column.
    return bool(np.sqrt(2.0 * energy) > MAX_EXCESS_SPEED_KM_S * KM_S_IN_AU_PER_DAY)


from layup.convert import convert
from layup.iod import filter_candidates_by_residual, get_iod, iod_methods, partition_close_approach

from layup.utilities.astrometric_uncertainty import astrometric_uncertainty_Veres2017
from layup.utilities.data_processing_utilities import (
    get_nongrav_cov_columns,
    LayupObservatory,
    create_chunks,
    get_cov_columns,
    get_format,
    parse_fit_result,
    process_data_by_id,
    resolve_num_workers,
)
from layup.utilities.datetime_conversions import convert_tdb_date_to_julian_date
from layup.utilities.debiasing import debias, generate_bias_dict
from layup.utilities.file_io import (
    ADESXMLDataReader,
    CSVDataReader,
    HDF5DataReader,
    Obs80DataReader,
)
from layup.utilities.file_io.file_output import append_hdf5, write_csv, write_hdf5
from layup.utilities.cache_location import default_cache_dir

logger = logging.getLogger(__name__)

# Observed sky-motion rates (ADES `raRate`/`decRate`) arrive in arcsec/hour and
# follow the great-circle convention: `raRate` is cos(Dec)*dRA/dt, NOT the bare
# coordinate rate dRA/dt. This matches Sorcha's `RARateCosDec` output (which
# projects drho_hat/dt onto A = (-sinRA, cosRA, 0)) and layup's own residual,
# which projects onto the same tangent vector `a_vec` -- so an observed rate is
# compared directly to omega.a_vec with no extra cos(Dec) factor. Internally the
# fitter works in radians and AU/day, so omega = d(rho_hat)/dt is in rad/day;
# convert the observed rates from arcsec/hour to rad/day at ingest.
ARCSEC_PER_HOUR_TO_RAD_PER_DAY = (np.pi / 180.0 / 3600.0) * 24.0

# Radar (delay/Doppler) observables arrive in JPL units: round-trip delay in
# microseconds and Doppler shift in Hz at a per-observation transmit frequency
# `freqTx` (Hz). The fitter models round-trip delay in days and round-trip
# range-rate in au/day (see RadarObservation in detection.cpp), so convert at
# ingest, mirroring the streak rate convention above:
#   delay[days]     = delay[us] * 1e-6 / 86400
#   doppler[au/day] = -c * doppler[Hz] / freqTx[Hz]
# The Doppler sign follows F = -(f_tx/c) * d(round-trip range)/dt, so a positive
# (receding) range-rate produces a negative frequency shift.
US_TO_DAYS = 1.0e-6 / 86400.0
# Fallback 1-sigma weights when the JPL uncertainty columns are absent: ~1 us of
# round-trip delay and ~1 Hz of Doppler (converted per observation via freqTx).
_DEFAULT_DELAY_UNC_DAYS = US_TO_DAYS
_DEFAULT_DOPPLER_UNC_HZ = 1.0

# The list of required input column names for the provided observations to be fit.
# Note: This should not include the primary id column name.
REQUIRED_INPUT_OBSERVATIONS_COLUMN_NAMES = [
    (
        set(["ra", "dec"]),  # Either `ra` and `dec` must be in the file
        set(["raRate", "decRate"]),  # Or `raRate` and `decRate` must be in the file
        set(["delay"]),  # Or a radar round-trip delay (us)
        set(["doppler"]),  # Or a radar Doppler shift (Hz; needs `freqTx`)
    ),
    "obsTime",
    "stn",
]

# The list of required column names for the guessed orbits (if provided).
# Note: This should now include the primary id column name.
REQUIRED_INPUT_GUESS_COLUMN_NAMES = [
    "epochMJD_TDB",
    "FORMAT",
]

INPUT_FORMAT_READERS = {
    "MPC80col": (Obs80DataReader, None),
    "ADES_csv": (CSVDataReader, "csv"),
    "ADES_psv": (CSVDataReader, "psv"),
    "ADES_xml": (ADESXMLDataReader, None),
    "ADES_hdf5": (HDF5DataReader, None),
}


def _run_fit(assist_ephem, initial_guess, observations, engine, iter_max=100, conv_frac=0.0):
    """Dispatch a single LM fit step to the configured engine.

    Centralizing the dispatch here keeps do_fit's IOD-then-fit pipeline
    parameterization-agnostic and lets us add new engines (e.g., a
    future distance-dispatched 'auto') with a single edit instead of
    threading the choice through every call site.

    `iter_max` is the LM iteration budget used by the multi-root picker's
    two-tier (cheap-screen then full) passes. The Cartesian engine honors
    it; the BK-native engine uses its own internal cap (it takes `mu` for
    the bound-orbit energy prior rather than an iteration budget), so
    `iter_max` is ignored on that path.

    `conv_frac` is issue #477's scaled convergence tolerance, as a fraction
    of each parameter's marginal sigma; 0.0 (the default) keeps the absolute
    test and is exactly the current behaviour. Like `iter_max` it reaches the
    Cartesian engine only -- the BK-native fitter has its own convergence
    test and is deliberately left on the absolute one.
    """
    if engine == "cartesian":
        return run_from_vector_with_initial_guess(
            assist_ephem, initial_guess, observations, iter_max, conv_frac=conv_frac
        )
    if engine == "bk_native":
        return run_bk_native_fit(assist_ephem, initial_guess, observations, MU_SUN)
    raise ValueError(f"Unknown engine {engine!r}; expected one of 'cartesian', 'bk_native'.")


# Non-gravitational Marsden parameters and their FitResult/C++ bitmask bits.
_NONGRAV_BITS = {"A1": 1, "A2": 2, "A3": 4}


def _parse_nongrav(fit_nongrav):
    """Normalize the ``fit_nongrav`` argument to ``(mask, names)``.

    Accepts ``False``/``None`` (no non-grav fit), ``True`` (== ``["A2"]``, the
    common asteroid Yarkovsky case), a string naming params (e.g. ``"A2"``,
    ``"A1A2A3"``, ``"A1,A3"``), or an iterable of names. Returns the C++ bitmask
    (bits 1/2/4 for A1/A2/A3) and the selected names ordered A1, A2, A3.
    """
    if not fit_nongrav:
        return 0, []
    if fit_nongrav is True:
        sel = {"A2"}
    elif isinstance(fit_nongrav, str):
        sel = set(re.findall(r"A[123]", fit_nongrav.upper()))
    else:
        sel = {str(s).upper() for s in fit_nongrav}
    names = [n for n in ("A1", "A2", "A3") if n in sel]
    if not names:
        raise ValueError(f"fit_nongrav={fit_nongrav!r}: expected some of 'A1', 'A2', 'A3'.")
    return sum(_NONGRAV_BITS[n] for n in names), names


# fit_nongrav="auto" model ladder (issue #357): non-grav models are tried in
# increasing complexity, and the first that converges, is well-conditioned
# (flag 0), and is statistically warranted (see NongravAutoThresholds) is adopted;
# otherwise the gravity-only fit is kept.
#
# Every SINGLE parameter is tried before any pair (issue #544). The ladder began
# as A2 -> A1A2 -> A1A2A3, which can only find a radial or out-of-plane
# acceleration by way of a rung that is already fitting A2 alongside it -- and
# that is not a detour, it is fatal, because the parameters are strongly
# correlated over a single apparition. Measured on 1I/'Oumuamua (222
# observations, Veres weights):
#
#     A1 alone      reduced chi2 0.217   A1 = 2.06e-07   8.7 sigma
#     A2 alone                   0.372   A2 = -2.36e-08  2.8 sigma
#     A3 alone                   0.389   A3 = -6.06e-09  0.8 sigma
#     A1 + A2                    0.218   A1 8.2 sigma, A2 0.1 sigma
#     A1 + A2 + A3               0.218   A1 0.9 sigma  <-- from 8.7
#
# The triplet does not fit better -- reduced chi2 is unchanged to three
# decimals -- it just divides one detection between three parameters and
# inflates the uncertainty tenfold. A2 is kept first so that an asteroid with a
# Yarkovsky signal still selects the model it selected before.
_AUTO_NONGRAV_LADDER = (
    (("A2",), ("A1",), ("A3",)),
    (("A1", "A2"),),
    (("A1", "A2", "A3"),),
)


@dataclass(frozen=True)
class NongravAutoThresholds:
    """Decision thresholds for adaptive non-grav selection (``fit_nongrav="auto"``,
    issue #357). Pass a customized instance to ``orbitfit`` to tune how readily a
    non-gravitational model is adopted; the defaults reproduce the standard
    "introduce a non-grav only when gravity is unacceptable and the parameter is
    statistically warranted" behavior.

    Parameters
    ----------
    accept_reduced_chi2 : float
        A gravity-only fit whose reduced chi-square is at or below this is kept
        as-is; non-grav models are tried only above it. Default 1.5.

        This is a COST control, not a statistical one, and it is worth knowing
        when it will not do what it looks like it does. It assumes that omitting
        a real non-gravitational acceleration pushes the gravity-only reduced
        chi-square above the threshold. That holds only when the astrometric
        uncertainties are calibrated. Where they are conservative -- which is
        most of the archive, since the majority of modern astrometry is weighted
        by the Veres et al. (2017) catch-all rather than a per-station value --
        the reduced chi-square sits well below 1 whether or not the acceleration
        is there, and no non-grav model is ever tried. 1I/'Oumuamua fits
        gravity-only at 0.263 and carries an 8.7-sigma A1 (issue #544).

        Set this to 0.0 to disable the early accept and always walk the ladder,
        at the cost of up to five extra fits per object.
    delta_chi2_per_param : float
        Minimum chi-square drop required per added non-grav parameter to adopt a
        model (9.0 ~ 3-sigma). Default 9.0.
    nsigma : float
        Each added non-grav parameter must exceed this many times its 1-sigma
        uncertainty to be adopted. Default 3.0.
    """

    accept_reduced_chi2: float = 1.5
    delta_chi2_per_param: float = 9.0
    nsigma: float = 3.0


_AUTO_DEFAULT_THRESHOLDS = NongravAutoThresholds()


def _gravity_fit_acceptable(csq, ndof, thresholds=_AUTO_DEFAULT_THRESHOLDS):
    """Whether a gravity-only fit is good enough that no non-grav is warranted.

    True when the reduced chi-square is at or below the acceptance threshold (or
    there are no degrees of freedom to judge it by).
    """
    return ndof <= 0 or csq / ndof <= thresholds.accept_reduced_chi2


def _nongrav_warranted(csq_gravity, res_ng, names, thresholds=_AUTO_DEFAULT_THRESHOLDS):
    """Whether adopting the (converged, well-conditioned) non-grav fit ``res_ng``
    for parameters ``names`` over the gravity-only fit is statistically warranted:
    a significant chi-square drop AND every added parameter individually significant.
    """
    if (csq_gravity - res_ng.csq) <= thresholds.delta_chi2_per_param * len(names):
        return False  # chi-square improvement not significant for the added parameter(s)
    return all(
        abs(getattr(res_ng, n.lower())) > thresholds.nsigma * getattr(res_ng, n.lower() + "_unc")
        for n in names
    )


def _gofr_arg(nongrav_gr):
    """Normalize a non-grav g(r) argument to the ``[alpha, nm, nn, nk, r0]`` list the
    C++ fit expects (empty -> the default inverse-square law)."""
    if nongrav_gr is None:
        return []
    gr = list(nongrav_gr)
    if len(gr) != 5:
        raise ValueError("nongrav_gr must be [alpha, nm, nn, nk, r0] (5 values) or None")
    return [float(v) for v in gr]


def _select_nongrav_auto(
    assist_ephem, res_grav, observations, thresholds=_AUTO_DEFAULT_THRESHOLDS, gofr=None, conv_frac=0.0
):
    """Adaptive non-grav selection for ``fit_nongrav="auto"`` (issue #357).

    ``res_grav`` is the converged gravity-only fit. Returns the most parsimonious
    acceptable model: the gravity-only result unless a non-grav model is both
    well-conditioned (flag 0) and statistically warranted per ``thresholds``.
    ``gofr`` selects the g(r) sublimation law (see ``orbitfit``'s ``nongrav_gr``).
    """
    if _gravity_fit_acceptable(res_grav.csq, res_grav.ndof, thresholds):
        return res_grav  # gravity-only fit is acceptable; no non-gravs needed
    gr = _gofr_arg(gofr)
    for tier in _AUTO_NONGRAV_LADDER:
        # Within a tier every model costs the same number of parameters, so
        # parsimony cannot choose between them and the largest chi-square drop
        # does. Taking the FIRST warranted model instead would make the answer
        # depend on the order the tier happens to be written in: on
        # 1I/'Oumuamua both A2 (3.7 sigma, dchi2 13.9) and A1 (10.9 sigma,
        # dchi2 119.0) are warranted, and A2 wins on position alone (#544).
        best = None
        for names in tier:
            mask = sum(_NONGRAV_BITS[n] for n in names)
            res_ng = run_from_vector_with_initial_guess(
                assist_ephem, res_grav, observations, nongrav_mask=mask, gofr=gr, conv_frac=conv_frac
            )
            if res_ng.flag != 0 or not _nongrav_warranted(res_grav.csq, res_ng, names, thresholds):
                continue
            if best is None or res_ng.csq < best.csq:
                best = res_ng
        if best is not None:
            return best  # best warranted model at the lowest workable complexity
    return res_grav  # no non-grav model is warranted


def _nongrav_cov_row(res, nongrav_names, success, per_arc=False):
    """Values for the get_nongrav_cov_columns block of one output row.

    The state-amplitude and amplitude-amplitude covariances of the parameters
    the fit adopted, and the g(r) law they refer to. NaN for parameters that
    were not adopted, for a failed fit, and for a per-arc fit, whose amplitudes
    change at an arc boundary that one joint covariance cannot describe.
    """
    names = [str(n).upper() for n in nongrav_names]
    if not names:
        return ()
    mask = getattr(res, "nongrav_mask", 0) if (success and not per_arc) else 0
    on = {n: bool(mask & _NONGRAV_BITS[n]) for n in names}
    idx = {"A1": 0, "A2": 1, "A3": 2}
    cross, acov = list(res.ng_cross), list(res.ng_cov)
    vals = [cross[i * 3 + idx[n]] if on[n] else np.nan for n in names for i in range(6)]
    vals += [
        acov[idx[a] * 3 + idx[b]] if (on[a] and on[b]) else np.nan
        for k, a in enumerate(names)
        for b in names[k + 1 :]
    ]
    vals += list(res.gofr) if any(on.values()) else [np.nan] * 5
    return tuple(vals)


def _get_result_dtypes(primary_id_column_name: str, nongrav_names=(), per_arc=False):
    """Helper function to create the result dtype with the correct primary ID column name.

    For each fitted non-gravitational parameter in ``nongrav_names`` (a subset of
    ``A1``/``A2``/``A3``), two columns are appended -- e.g. ``a2`` and ``a2_unc``
    (the value and its 1-sigma uncertainty, au/day^2). With no non-grav params the
    default 6-parameter output schema is unchanged.

    When ``per_arc`` is set (the two-apparition comet-linkage fit), the non-grav
    columns above hold the *earlier* arc's amplitudes and a second block
    ``a2_arc2``/``a2_arc2_unc`` is appended for the *later* arc. Both are opt-in,
    so the ordinary fit schema is unaffected.
    """
    per_arc_cols = []
    if per_arc:
        per_arc_cols = [
            (col, "f8") for n in nongrav_names for col in (n.lower() + "_arc2", n.lower() + "_arc2_unc")
        ]
    # Define a structured dtype to match the OrbfitResult fields
    return np.dtype(
        [
            (primary_id_column_name, "O"),  # Object ID
            ("csq", "f8"),  # Chi-square value
            ("ndof", "i4"),  # Number of degrees of freedom
            ("x", "f8"),  # The first of 6 state vector elements
            ("y", "f8"),
            ("z", "f8"),
            ("xdot", "f8"),
            ("ydot", "f8"),
            ("zdot", "f8"),  # The last of 6 state vector elements
            ("epochMJD_TDB", "f8"),  # Epoch
            ("niter", "i4"),  # Number of iterations
            ("method", "O"),  # Method used for orbit fitting
            ("flag", "i4"),  # Single-character flag indicating success of the fit
            ("FORMAT", "O"),  # Orbit format
        ]
        + [(col_name, "f8") for col_name in get_cov_columns()]  # Flat covariance matrix (36 elements)
        # Fit outcome as independent facts. Grouped with
        # the other unconditional columns, before the optional non-grav ones, so
        # that both existing layout invariants still hold: the fingerprint stays
        # last, and the non-grav columns stay immediately before it.
        + [(name, "i1") for name in OUTCOME_COLUMNS]
        # Joint covariance of a non-grav fit beyond the 6x6 state block, and its
        # g(r) law (get_nongrav_cov_columns). Placed ahead of the value columns
        # so those keep their place immediately before the fingerprint.
        + [(col, "f8") for col in get_nongrav_cov_columns(nongrav_names)]
        + [  # non-grav params (issue #351), value + 1-sigma per fitted param
            (col, "f8") for n in nongrav_names for col in (n.lower(), n.lower() + "_unc")
        ]
        + per_arc_cols  # later-arc non-grav amplitudes (comet linkage), when per_arc
        # Observation provenance / incremental fingerprint (issue #419): a
        # deterministic hash of the observation set this orbit was fit from, plus
        # the number of fittable observations. Kept last so the positional output
        # tuples above the conditional non-grav columns are unaffected. Lets a
        # steady-state pipeline skip re-fitting objects whose observations are
        # unchanged since the prior catalog (see ``_obs_fingerprint``).
        + [("obs_hash", "O"), ("nobs_fit", "i4")]
    )


# Observation columns that determine the fit and therefore the fingerprint. Any
# change to these (new obs, corrected astrometry, changed uncertainties) yields a
# different hash and forces a re-fit; changes to purely cosmetic columns (e.g. a
# magnitude) do not. Only the columns actually present in the data are hashed.
_FINGERPRINT_COLUMNS = (
    "obsTime",  # epoch
    "ra",
    "dec",  # optical astrometry (raw, pre-debias)
    "stn",  # observatory code
    "raStar",
    "decStar",  # occultation astrometry
    "rmsRA",
    "rmsDec",  # reported astrometric uncertainties
    "astCat",  # star catalog (feeds debiasing + weighting)
    "raRate",
    "decRate",
    "rmsRArate",
    "rmsDecrate",  # streak rates
    "delay",
    "doppler",
    "freqTx",  # radar observables
)


def _fmt_fingerprint_value(v):
    """Canonical, round-trip-stable string for one observation field value.

    Uses Python's shortest round-trip ``repr`` for floats (deterministic across
    runs and platforms) and decodes bytes so a numpy ``S``/``O`` string column
    hashes identically however it was loaded.
    """
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, (np.floating, float)):
        return repr(float(v))
    return str(v)


def _obs_fingerprint(data, column_names):
    """Deterministic fingerprint of an object's fittable observation set.

    Returns ``(nobs, hash16)`` where ``nobs`` is the row count and ``hash16`` is a
    16-hex-character SHA-1 digest over the fit-relevant columns (``_FINGERPRINT_COLUMNS``).
    The per-row strings are sorted before hashing, so the fingerprint is
    order-independent: the same physical observations produce the same hash
    regardless of row order (an LM fit over a set is itself order-independent).
    Computed on the raw observations before any in-place debiasing so it reflects
    what was reported, not the current bias model.
    """
    cols = [c for c in _FINGERPRINT_COLUMNS if c in column_names]
    rows = ["\x1f".join(_fmt_fingerprint_value(d[c]) for c in cols) for d in data]
    rows.sort()
    payload = "\x1e".join(rows).encode("utf-8")
    return len(rows), hashlib.sha1(payload).hexdigest()[:16]


def _is_radar(d, column_names):
    """True if a row carries a populated radar observable (delay or Doppler).

    Radar rows have no ra/dec; they are dispatched to ``Observation.from_radar``
    rather than the astrometry/streak factories.
    """
    has_delay = "delay" in column_names and not np.isnan(d["delay"])
    has_doppler = "doppler" in column_names and not np.isnan(d["doppler"])
    return has_delay or has_doppler


def _radar_observation(objID, d, epoch_jd, column_names):
    """Build a radar ``Observation`` from a row, converting JPL units to the
    fitter's internal units.

    Bistatic measurements are modelled. An ``Observation`` carries the receiving
    station and, separately, the transmitting antenna's state at the transmit
    epoch (``tx_pos``/``tx_vel``, gated by ``has_tx``), so the up leg uses the
    antenna that actually transmitted rather than the receiver extrapolated
    backwards. ``_append_transmitter_state`` resolves it from ``trx`` -- the ADES
    field -- or the ``stnTx`` alias; without either, the receiving station is used
    and the monostatic case is unchanged.

    The one case that still falls back is an object with **no delay row at all**.
    The transmit epoch is ``t_receive - tau``, and a Doppler-only row takes tau
    interpolated from the object's own delay rows; with none to interpolate from,
    the model extrapolates the receive station. So the criterion for a usable
    bistatic fit is that the object carries at least one delay measurement, not
    that the measurement is monostatic.

    delay (us, round-trip) -> days; Doppler (Hz) -> round-trip range-rate
    (au/day) via the per-observation transmit frequency ``freqTx``. The
    barycentric observer position/velocity columns (x,y,z,vx,vy,vz) must already
    be present (added by ``orbitfit``); the observer acceleration columns
    (ax,ay,az) drive the two-leg light-time model and default to zero when
    absent. 1-sigma uncertainties come from ``rmsDelay``/``rmsDoppler`` when
    present, else the module defaults.
    """
    has_delay = "delay" in column_names and not np.isnan(d["delay"])
    has_doppler = "doppler" in column_names and not np.isnan(d["doppler"])

    f_tx = d["freqTx"] if "freqTx" in column_names else np.nan
    if has_doppler and (np.isnan(f_tx) or f_tx == 0.0):
        raise ValueError(f"Radar Doppler observation for {objID} requires a nonzero 'freqTx' (Hz).")

    delay_days = (d["delay"] * US_TO_DAYS) if has_delay else 0.0
    doppler_audy = (-SPEED_OF_LIGHT * d["doppler"] / f_tx) if has_doppler else 0.0

    if "rmsDelay" in column_names and not np.isnan(d["rmsDelay"]):
        delay_unc = abs(d["rmsDelay"]) * US_TO_DAYS
    else:
        delay_unc = _DEFAULT_DELAY_UNC_DAYS

    if has_doppler:
        rms_hz = (
            d["rmsDoppler"]
            if ("rmsDoppler" in column_names and not np.isnan(d["rmsDoppler"]))
            else _DEFAULT_DOPPLER_UNC_HZ
        )
        doppler_unc = abs(SPEED_OF_LIGHT * rms_hz / f_tx)
    else:
        doppler_unc = abs(SPEED_OF_LIGHT * _DEFAULT_DOPPLER_UNC_HZ / f_tx) if not np.isnan(f_tx) else 1.0

    if all(c in column_names for c in ("ax", "ay", "az")):
        observer_acc = [float(d["ax"]), float(d["ay"]), float(d["az"])]
    else:
        observer_acc = [0.0, 0.0, 0.0]

    # Transmitting antenna at the transmit epoch (issue #528). When absent the
    # C++ falls back to extrapolating the receive station, as it did before.
    tx_cols = ("txx", "txy", "txz", "txvx", "txvy", "txvz")
    has_tx = all(c in column_names for c in tx_cols) and not np.isnan(d["txx"])
    tx_pos = [float(d["txx"]), float(d["txy"]), float(d["txz"])] if has_tx else [0.0, 0.0, 0.0]
    tx_vel = [float(d["txvx"]), float(d["txvy"]), float(d["txvz"])] if has_tx else [0.0, 0.0, 0.0]

    return Observation.from_radar_with_id(
        str(objID),
        delay_days,
        doppler_audy,
        has_delay,
        has_doppler,
        epoch_jd,
        [d["x"], d["y"], d["z"]],  # Barycentric observer position
        [d["vx"], d["vy"], d["vz"]],  # Barycentric observer velocity
        delay_unc,
        doppler_unc,
        observer_acc,  # Barycentric observer acceleration (au/day^2)
        tx_pos,  # Transmitting antenna state at the transmit epoch
        tx_vel,
        has_tx,
    )


def _append_transmitter_state(data, observatory, id_column=None):
    """Append the transmitting antenna's state at the transmit epoch (issue #528).

    Columns ``txx, txy, txz, txvx, txvy, txvz``. The radar up leg uses these
    directly instead of extrapolating the receive station back to the transmit
    time. That fixes two things at once: the antenna is the one that actually
    transmitted, which for a bistatic measurement is not the receiver, and the
    Taylor truncation disappears.

    The transmit epoch is ``t_receive - tau``. Rows carrying a delay give tau
    from the observable. Rows without one -- Doppler-only, which is what all of
    (6489) Golevka's bistatic observations are -- take tau interpolated from
    this object's delay rows, which vary smoothly (46.5 to 47.2 s across its
    1995 apparition). With no delay rows at all there is nothing to interpolate
    from, so those rows are left without a transmitter state and the model falls
    back to extrapolating.

    The transmitting antenna is named by ``trx``, the ADES field for it, so a
    dataset carrying ADES radar columns needs no renaming; ``stnTx`` is accepted
    as an alias. Without either, the receiving station is used, which is the
    monostatic case and leaves behaviour unchanged.

    The interpolation runs within each object when ``id_column`` is given, so
    one object's delays never set another's transmit epoch. An object with no
    delay rows of its own gets NaN transmitter columns, so its rows fall back to
    extrapolating, as they would if it were fitted alone.
    """
    names = data.dtype.names
    tx_col = "trx" if "trx" in names else ("stnTx" if "stnTx" in names else None)
    if tx_col is None or "delay" not in names:
        return data
    has_delay = np.isfinite(data["delay"])
    if not has_delay.any():
        return data
    if id_column is not None and id_column in names:
        groups = [np.nonzero(data[id_column] == oid)[0] for oid in np.unique(data[id_column])]
    else:
        groups = [np.arange(len(data))]
    tau_s = np.full(len(data), np.nan)
    for rows in groups:
        rows_delay = rows[has_delay[rows]]
        if len(rows_delay) == 0:
            continue
        order = np.argsort(data["et"][rows_delay])
        tau_s[rows] = np.interp(
            data["et"][rows], data["et"][rows_delay][order], (data["delay"][rows_delay] * 1e-6)[order]
        )
    shifted = data.copy()
    shifted["stn"] = np.array([_transmitter_code(t) or str(v) for t, v in zip(data[tx_col], data["stn"])])
    no_tau = ~np.isfinite(tau_s)
    shifted["et"] = np.where(no_tau, data["et"], data["et"] - tau_s)
    pv = np.atleast_1d(observatory.obscodes_to_barycentric(shifted))
    for c in ("x", "y", "z", "vx", "vy", "vz"):
        pv[c] = np.where(no_tau, np.nan, pv[c])
    return rfn.append_fields(
        data,
        ["txx", "txy", "txz", "txvx", "txvy", "txvz"],
        [pv["x"], pv["y"], pv["z"], pv["vx"], pv["vy"], pv["vz"]],
        usemask=False,
        asrecarray=True,
    )


def _transmitter_code(value):
    """The transmitter station code in ``value``, or "" when it is blank or missing.

    An all-blank ``trx`` column can be read as floats, so NaN counts as missing,
    as does the string "nan". A whole-number float is written as an integer.
    """
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return ""
        # A code read as a number (-14.0 for "-14"). The readers keep these
        # columns as text, so this only covers arrays built some other way; a
        # leading zero lost in such an array cannot be recovered here.
        if float(value).is_integer():
            return str(int(value))
    code = str(value).strip()
    return "" if code.lower() == "nan" else code


def _append_observer_acceleration(data, observatory, dt_sec=2.0):
    """Append barycentric observer acceleration columns (ax, ay, az; au/day^2).

    Finite-differences the barycentric station velocity from
    ``obscodes_to_barycentric`` at the observation epoch +/- ``dt_sec``. Used only
    by radar observations, whose two-leg light-time model extrapolates the station
    state back to the signal transmit time. Requires the ``et`` column (seconds
    past J2000, TDB) that ``orbitfit`` adds before computing the observer states.
    """

    def _vel(et_offset_sec):
        shifted = data.copy()
        shifted["et"] = data["et"] + et_offset_sec
        pv = np.atleast_1d(observatory.obscodes_to_barycentric(shifted))
        return np.stack([pv["vx"], pv["vy"], pv["vz"]], axis=-1)

    # d(velocity[au/day]) / d(time[day]); 2*dt_sec seconds = 2*dt_sec/86400 days.
    scale = 86400.0 / (2.0 * dt_sec)
    acc = (_vel(dt_sec) - _vel(-dt_sec)) * scale
    acc = np.atleast_2d(acc)
    return rfn.append_fields(
        data, ["ax", "ay", "az"], [acc[:, 0], acc[:, 1], acc[:, 2]], usemask=False, asrecarray=True
    )


def _is_occultation(data):
    """Check if a given data point is an occultation measurement.
    An occultation measurement is indicated by the lack of ra and dec values.

    Parameters
    ----------
    data : numpy structured array
        The object data to check for occultation measurements.

    Returns
    -------
    bool
        True if the data point is an occultation measurement, False otherwise."""
    names = data.dtype.names
    if not all(c in names for c in ("raStar", "decStar", "deltaRA", "deltaDec")):
        return False
    if not (_is_finite_value(data["raStar"]) and _is_finite_value(data["decStar"])):
        return False
    return not (_is_finite_value(data["ra"]) and _is_finite_value(data["dec"]))


def _is_finite_value(value):
    """True if ``value`` is a finite number. None, NaN, and blank strings are not."""
    if value is None:
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _use_star_astrometry(data):
    """Use occulting star's astrometry to replace the ra and dec values.

    Notes
    -----
    The units are a bit odd here. raStar and decStar are in degrees. However, deltaRA
    and deltaDec are in arcseconds. Thus will either convert to degrees or radians
    depending on the context.

    For more details see the ADES description here:
    https://github.com/IAU-ADES/ADES-Master/blob/master/ADES_Description.pdf

    Parameters
    ----------
    data : numpy structured array
        The object data to replace the ra and dec values.

    Returns
    -------
    data : numpy structured array
        The object data with the ra and dec values replaced by the star's astrometry.
    """
    delta_ra = data["deltaRA"] if _is_finite_value(data["deltaRA"]) else 0.0
    delta_dec = data["deltaDec"] if _is_finite_value(data["deltaDec"]) else 0.0
    if not (_is_finite_value(data["deltaRA"]) and _is_finite_value(data["deltaDec"])):
        logger.warning(
            "Occultation row at %s has a blank deltaRA or deltaDec; taking the blank offset as 0.",
            data["obsTime"] if "obsTime" in data.dtype.names else "unknown time",
        )
    data["ra"] = data["raStar"] + (delta_ra / 3600) / np.cos(data["decStar"] * np.pi / 180.0)
    data["dec"] = data["decStar"] + (delta_dec / 3600)
    return data


def _split_by_index(input_list, indices):
    """Split an input list into a list of sublists, with break
    points at the provided indices.

    Parameters
    ----------
    input_list : a list of, in this case, integers.
    indices : a list of indices at which to split the input list.

    Returns
    -------
    list of lists."""
    result = []
    sublist = []
    for i, _ in enumerate(input_list):
        if i in indices:
            result.append(sublist)
            sublist = [i]
        else:
            sublist.append(i)
    result.append(sublist)  # Append the last sublist
    return result


def _time_distance(ic0, ic1, jds):
    """Find the separation in time between two set of indices
    (index chunks), given the corresponding set of julian dates.

    Parameters
    ----------
    ic0 : a list of indices (index chunk 0)
    ic1 : a list of indices (index chunk 1)
    jds : a collection of julian dates.

    Returns
    -------
    float : the size of the time gap separating the two chunks.
    """
    if ic0 == ic1:
        return 0.0
    jds0 = jds[ic0]
    jds1 = jds[ic1]
    td0 = np.abs(jds0.min() - jds1.max())
    td1 = np.abs(jds1.min() - jds0.max())
    return min(td0, td1)


def _nearest_chunk(target, index_chunks, jds, self_match=False):
    """Given an index chunk (target) and the set of all the index
    chunks, find the index chunk that is nearest in time, that has
    the smallest separation in time.

    Parameters
    ----------
    target : a list of indices (index chunk)
    index_chunks : a list of lists of indices
    jds : a collection of julian dates.
    self_match : allow the target to match to itself

    Returns
    -------
    list : the nearest index chunk.
    float : the separation in time between the target and the nearest chunk.

    """
    min_dist = np.inf
    nc = None
    for i, ic in enumerate(index_chunks):
        if ic == target and self_match:
            min_dist = 0.0
            nc = ic
        elif ic == target:
            continue
        else:
            td = _time_distance(target, ic, jds)
            if td < min_dist:
                min_dist = td
                nc = ic
    return nc, min_dist


def _next_nearest(chunk_sequence, index_chunks, jds):
    """Given a sequence of index chunks and a collection of other index
    chunks, find the index chunk that is nearest in time to the sequence.
    This will be the next one to include in the fit.

    Parameters
    ----------
    chunk_sequence : a list of lists of indices
    index_chunks : a list of lists of indices
    jds : a collection of julian dates.
    self_match : allow the target to match to itself

    Returns
    -------
    list : the nearest index chunk.
    """
    nc = min([_nearest_chunk(target, index_chunks, jds) for target in chunk_sequence], key=lambda x: x[1])
    return nc[0]


def _iterate_sequence(sequence, other_chunks, jds):
    """Given a sequence of index chunks and a collection of other index
    chunks, iteratively build the sequence.

    Parameters
    ----------
    sequence : a list of lists of indices (the start of the sequence)
    other_chunks : a list of lists of indices
    jds : a collection of julian dates.

    Returns
    -------
    list of lists : the resulting list of lists of indices
    """
    seq = sequence.copy()
    ocs = other_chunks.copy()
    while ocs != []:
        nc = _next_nearest(seq, ocs, jds)
        seq.append(nc)
        ocs.remove(nc)
    return seq


def _build_sequence(jds, sep_dt=90.0):
    """Given a set of julian dates, in the order of the observations,
    split the observations into sets of indices that have gaps of at
    least sep_dt (days) between them.  These are index chunks.  Then
    develop a sequence of the index chunks that will be fit in order.
    The first chunk will have the longest time span.  The next will
    be the closest in time to the first.  The next will be the closest
    in time to the first two, etc.

    Parameters
    ----------
    jds : a collection of julian dates in order of the observations (sorted).
    sep_dt: float the mininum separation between chunks


    Returns
    -------
    list of lists : the resulting sequence of lists of indices that
    will be fit.
    """
    intervals = jds[1:] - jds[:-1]
    intervals = np.insert(intervals, 0, 0.0, axis=0)
    index_chunks = _split_by_index(jds, np.argwhere(intervals > sep_dt))
    start_index = np.argmax([jds[ic].max() - jds[ic].min() for ic in index_chunks])
    start_chunk = index_chunks[start_index]
    remainder = index_chunks.copy()
    remainder.remove(start_chunk)
    seq = _iterate_sequence([start_chunk], remainder, jds)
    return seq


# ---------------------------------------------------------------------------
# Fit outcome
#
# `flag` is one integer carrying three unrelated things: whether the estimator
# converged, how far along the pipeline it stopped, and which post-convergence
# check rejected it. Those are not mutually exclusive, so one integer cannot
# hold them -- the driver used to write its stage marker over a check verdict,
# reporting a fit that *had* reached a solution as one that never did.
#
# The columns below report each fact on its own and leave the combining to the
# reader. `flag` is unchanged and remains the summary. The values themselves
# live in constants.py, with the other output-format constants.
# ---------------------------------------------------------------------------


@dataclass
class FitOutcome:
    """What happened to one fit, as independent facts.

    ``FitResult`` is a pybind11 class declared without ``py::dynamic_attr()``, so
    these cannot be attached to it; they are carried here instead and written to
    their own output columns.
    """

    converged: bool = False  # the differential correction reached a solution
    stage: int = STAGE_NOT_ATTEMPTED  # how far the pipeline got
    failed_csq: bool = False  # rejected: chi-square per degree of freedom above threshold
    failed_cov: bool = False  # rejected: covariance degenerate, or a variance non-positive
    failed_physical: bool = False  # rejected: hyperbolic excess speed implausible

    def record(self, fit):
        """Read the fitter's own verdict, before any driver flag overwrites it."""
        self.converged = fit.flag in CONVERGED_FLAGS
        gate = CXX_GATE_FLAGS.get(fit.flag)
        if gate is not None:
            setattr(self, gate, True)

    def as_row(self, flag):
        """The output columns, in ``OUTCOME_COLUMNS`` order.

        ``accepted`` is derived from the flag the row actually carries rather
        than tracked alongside these facts, so the two cannot disagree. It is
        taken last, after any stage marker has overwritten the fitter's own
        verdict, because that overwritten value is what a reader will see.
        """
        return (
            int(flag == FLAG_CONVERGED),
            int(self.converged),
            int(self.stage),
            int(self.failed_csq),
            int(self.failed_cov),
            int(self.failed_physical),
        )

    @classmethod
    def from_flag(cls, flag):
        """Reconstruct what the summary flag still permits, for the paths that do
        not run through ``do_fit`` and so never observed the intermediate state.
        Lossy by construction -- a gate verdict that was overwritten is gone."""
        outcome = cls()
        outcome.converged = flag in CONVERGED_FLAGS
        gate = CXX_GATE_FLAGS.get(flag)
        if gate is not None:
            setattr(outcome, gate, True)
        if flag == FLAG_IMPLAUSIBLE_ORBIT:
            outcome.failed_physical = True
        outcome.stage = {
            FLAG_CONVERGED: STAGE_COMPLETE,
            FLAG_CSQ_TOO_LARGE: STAGE_COMPLETE,
            FLAG_DEGENERATE_COV: STAGE_COMPLETE,
            FLAG_IMPLAUSIBLE_ORBIT: STAGE_COMPLETE,
            FLAG_UNDERDETERMINED: STAGE_COMPLETE,
            FLAG_RANK_DEFICIENT: STAGE_COMPLETE,
            FLAG_NO_ROOT_CONVERGED: STAGE_PRIMARY,
            FLAG_BUILDUP_FAILED: STAGE_BUILDUP,
            FLAG_NO_SOLUTION: STAGE_NO_CANDIDATES,
            FLAG_PRIOR_NOT_POSITIVE_DEFINITE: STAGE_INCREMENTAL,
            FLAG_INCREMENTAL_NO_FULL_OBS: STAGE_INCREMENTAL,
        }.get(flag, STAGE_NOT_ATTEMPTED)
        return outcome


def create_empty_result(id, dtypes):
    """Create an empty return object

    Parameters
    ----------
    id : str
        The id of the object to provide an empty result for
    dtypes : np.array
        The list of datatypes for the structured array.

    Returns
    -------
    np.array
        Empty numpy structured array
    """
    return np.array(
        [
            (
                id,
                np.nan,  # csq
                0,  # ndof
            )
            + (np.nan,) * 6  # Flat state vector
            + (
                np.nan,  # epoch
                0,  # niter
                np.nan,  # method
                FLAG_NOT_ATTEMPTED,  # flag
                "NONE",  # format
            )
            + (np.nan,) * 36  # Flat covariance matrix
            # never attempted: not converged, no stage reached, no gate applied
            + (FitOutcome().as_row(FLAG_NOT_ATTEMPTED) if "converged" in dtypes.names else ())
            # joint-covariance and g(r) columns, then the non-grav values (issue
            # #351): NaN per a1/a2/a3 (+ _unc) that is present
            + tuple(
                np.nan for _ in get_nongrav_cov_columns([n for n in ("a1", "a2", "a3") if n in dtypes.names])
            )
            + tuple(np.nan for n in ("a1", "a2", "a3") if n in dtypes.names for _ in (0, 1))
            # obs fingerprint (issue #419): empty hash never matches, so a failed
            # or invalid fit is always retried next cycle rather than skipped.
            + (("", 0) if "obs_hash" in dtypes.names else ())
        ],
        dtype=dtypes,
    )


def _carry_forward_result(prior_row, dtypes):
    """Copy a prior fit result forward under the current output dtype (issue #419).

    Used by the skip-unchanged path: when an object's observations are unchanged,
    its stored fit is emitted verbatim rather than recomputed. Fields shared with
    ``dtypes`` are copied by name (so the carried row is identical to the prior
    fit); any field present in ``dtypes`` but absent from the prior (e.g. a
    non-grav column the prior run did not fit) is left at its type default.
    """
    prior_row = prior_row[0] if getattr(prior_row, "shape", None) == (1,) else prior_row
    out = np.zeros(1, dtype=dtypes)
    for name in dtypes.names:
        if name in prior_row.dtype.names:
            out[name][0] = prior_row[name]
    return out


def _prior_rows_by_id(prior, primary_id_column_name):
    """Map each object id to one prior-fit row.

    For an object with several rows, use the first converged one (flag 0), or
    the first row if none converged. ``_orbitfit`` applies the same rule.
    """
    by_id = {}
    for row in prior:
        oid = row[primary_id_column_name]
        held = by_id.get(oid)
        if held is None or (int(held["flag"]) != 0 and int(row["flag"]) == 0):
            by_id[oid] = row
    return by_id


def _partition_unchanged(data, initial_guess, primary_id_column_name, fit_nongrav):
    """Split raw observations into (to_fit, carried_forward) by obs fingerprint.

    The steady-state pre-filter for ``orbitfit(skip_unchanged=True)`` (issue #419):
    an object whose fingerprint matches a converged prior fit over the same
    observation set is carried forward verbatim (cast to the current output
    dtype); every other object's rows are returned for fitting. Runs before any
    ephemeris/observatory setup, so a skipped object costs only a fingerprint
    hash. The fingerprint is computed on the raw (pre-debias) observations, so it
    matches the one ``_orbitfit`` stores.
    """
    _, nongrav_names = _parse_nongrav(fit_nongrav)
    out_dtype = _get_result_dtypes(primary_id_column_name, nongrav_names)
    prior = np.atleast_1d(initial_guess)
    prior_by_id = _prior_rows_by_id(prior, primary_id_column_name)
    ids = data[primary_id_column_name]
    keep = np.ones(len(data), dtype=bool)
    carried = []
    for oid in np.unique(ids):
        obj_mask = ids == oid
        nobs, obs_hash = _obs_fingerprint(data[obj_mask], data.dtype.names)
        p = prior_by_id.get(oid)
        if (
            p is not None
            and int(p["flag"]) == 0
            and "nobs_fit" in prior.dtype.names
            and int(p["nobs_fit"]) == nobs
            and str(p["obs_hash"]) == obs_hash
        ):
            keep[obj_mask] = False
            carried.append(_carry_forward_result(p, out_dtype))
    carried_arr = np.concatenate(carried) if carried else np.array([], dtype=out_dtype)
    return data[keep], carried_arr


def do_gauss_iod(observations, seq):
    """Backward-compat wrapper for the Gauss IOD.

    Prefer ``layup.iod.get_iod("gauss")`` for new code; this shim
    exists so callers that imported ``do_gauss_iod`` directly continue
    to work.
    """
    return get_iod("gauss")(observations, seq)


# Multi-root picker tuning. Both knobs are exposed to do_fit() callers
# in case downstream code wants to override them, but the defaults are
# what worked best on the diagnostic/scan and neo_scan datasets.
_PICKER_MIN_R_HELIO_AU = 0.3  # reject roots with r < this as unphysical
_PICKER_SCREEN_ITER_MAX = 80  # cheap LM budget for the first pass
_PICKER_FULL_ITER_MAX = 100  # full LM budget for the fallback pass

_PREFILTER_THRESHOLD_SIGMA = 1000.0  # held-out residual filter cutoff

# IAS15 adaptive-step controller used during the multi-root picker.
# With the legacy controller (mode 1), LM grinds for minutes on phantom
# Gauss roots whose trajectories pass close to Earth (the integrator
# chases ever-smaller steps to resolve the close encounter — 100-1000×
# wallclock blowup observed on diagnostic/scan). The newer (Pham, Rein
# & Spiegel 2024) controller, mode 2, steps through those encounters
# efficiently: it brings the same pathological cases from >120 s to
# sub-second with the identical recovered orbit, and unlike a step-size
# floor it is a better controller rather than a truncation, so it costs
# no accuracy on genuine close-Earth encounters. Set to -1 to leave
# ASSIST's default (legacy mode 1).
_PICKER_IAS15_ADAPTIVE_MODE = 2


# Cache of the Python-side assist.Ephem handle. The C-side get_ephem()
# from layup.routines returns the C struct; the Python residual filter
# needs the rebound/assist Python wrapper instead, so we cache one per
# cache_dir.


def _behind_observer(fit, observations):
    """True if ``fit`` puts the object behind the observer (#613).

    The optical residual is the same at a detection and at its antipode, so a
    fit can converge, with a good χ², on the mirrored orbit: every computed line
    of sight points away from its detection. Such an orbit is on the far side of
    the observer at every observation, so one observation settles it. Take the
    observation nearest the fit's epoch, move the state there in a straight line
    (a mirrored orbit is typically an au or more behind the observer, far beyond
    what the straight line misses over that interval), and test the sign of the
    range along the observed line of sight.
    """
    if not observations:
        return False
    o = min(observations, key=lambda ob: abs(ob.epoch - fit.epoch))
    s = np.asarray(fit.state, dtype=float)
    r = s[:3] + s[3:6] * (o.epoch - fit.epoch)
    rho_hat = np.asarray(o.rho_hat, dtype=float).ravel()
    return float(rho_hat @ (r - np.asarray(o.observer_position, dtype=float).ravel())) <= 0.0


def _pick_best_root(candidates, min_r_au, observations=None):
    """Pick the best converged candidate from a list of LM results.

    "Best" means smallest χ² among candidates that

    1. report ``flag == 0`` (LM converged),
    2. are not behind the observer (when ``observations`` is given;
       a mirrored orbit, #613), and
    3. have heliocentric distance > ``min_r_au`` (physical orbit).

    Returns None if no candidate satisfies (1) and (2); in that case the
    caller typically retries at a larger LM budget. If those are met but
    (3) isn't, the smallest-χ² remaining root is still returned (better
    than nothing).
    """
    converged = [c for c in candidates if c.flag == 0]
    if observations is not None:
        converged = [c for c in converged if not _behind_observer(c, observations)]
    if not converged:
        return None
    sane = [c for c in converged if (c.state[0] ** 2 + c.state[1] ** 2 + c.state[2] ** 2) > min_r_au**2]
    pool = sane if sane else converged
    return min(pool, key=lambda c: c.csq)


def do_fit(
    observations,
    seq,
    cache_dir,
    iod="auto",
    engine="cartesian",
    screen_iter_max: int = _PICKER_SCREEN_ITER_MAX,
    full_iter_max: int = _PICKER_FULL_ITER_MAX,
    min_r_helio_AU: float = _PICKER_MIN_R_HELIO_AU,
    prefilter_threshold_sigma: float = _PREFILTER_THRESHOLD_SIGMA,
    picker_ias15_adaptive_mode: int = _PICKER_IAS15_ADAPTIVE_MODE,
    outcome: "FitOutcome | None" = None,
    conv_frac: float = 0.0,
):
    """Carry out an orbit fit to a list of observations.

    Pipeline:
      1. IOD: produce one or more candidate seed orbits via the
         registered method named by `iod` (default: "auto"). The
         registry lives in `layup.iod`; register new methods with
         `iod.register_iod(name, callable)`.
      2. Multi-root picker: run LM from every IOD candidate on the
         primary segment (`seq[0]`) at a cheap `screen_iter_max`
         budget. Pick the smallest-χ² converged candidate with
         heliocentric distance above `min_r_helio_AU`. If nothing
         converges at the cheap budget, retry at `full_iter_max`.
         Then refit on the full observation set.

    Parameters
    ----------
    observations : list
        Time-ordered list of layup Observations.
    seq : list of lists
        Per-segment index lists; seq[0] is the primary segment.
    cache_dir : str
        Directory holding the ASSIST kernels.
    iod : str
        Name of the registered IOD method "auto" (default) or "gauss". "auto" runs
        Gauss and falls back to the BK 5-parameter linear IOD (run_bk_iod) on the
        primary segment when every Gauss root fails to seed a converged fit.
    engine : str
        Which LM fitter to dispatch to.  Supported:
          - 'cartesian' (default): the existing 6D Cartesian-state fit.
          - 'bk_native': the universal Bernstein-Khushalani fit
            (run_bk_native_fit), with a fixed bound-orbit energy prior
            on gdot.  Recovers the Cartesian state at the same epoch.
    screen_iter_max, full_iter_max : int
        Two-tier LM iteration caps for the multi-root picker.
    min_r_helio_AU : float
        Lower bound on heliocentric distance for accepted IOD roots.

    Returns
    -------
    FitResult
        Best converged fit (flag == 0) when one exists, else a
        best-effort or sentinel FitResult with a non-zero flag.
    """

    if outcome is None:
        outcome = FitOutcome()

    # 'auto' is a strategy, not a registered IOD: seed candidates with Gauss,
    # then (after the picker, below) fall back to the BK 5-parameter linear IOD
    # if every Gauss root fails to converge. Any other value is a registry name.
    is_auto = isinstance(iod, str) and iod.lower() == "auto"
    try:
        iod_func = get_iod("gauss") if is_auto else (get_iod(iod) if isinstance(iod, str) else iod)
    except ValueError as e:
        raise ValueError(f"{e} Use iod.register_iod to add a new method.")
    # Normalize to a list: an IOD may legitimately return None (e.g. Gauss
    # finding no real roots), and the prefilter/picker below index and len() it.
    solns = list(iod_func(observations, seq) or [])

    # If the iod produced no candidates, surface a sentinel -- unless we're in
    # 'auto' mode, where the BK-IOD fallback below still has a shot.
    if not solns and not is_auto:
        logger.debug(f"IOD {iod!r} returned no candidates")
        x = FitResult()
        outcome.stage = STAGE_NO_CANDIDATES
        x.flag = FLAG_NO_SOLUTION
        return x

    # Pre-filter the IOD candidates by predicted-vs-observed residual
    # on every observation. The right Gauss root predicts the full
    # observation set within a few σ; phantom roots typically miss by
    # 10⁵+ σ. Throwing those out before any LM iteration runs cuts
    # the picker loop down to 1-2 LM fits per case in the common
    # case (vs up to 8 brute-force LMs). Loose threshold (default
    # 1000σ) so the right root is never rejected.
    if len(solns) > 1:
        before = len(solns)
        solns = filter_candidates_by_residual(
            solns, observations, get_ephem(cache_dir), threshold_sigma=prefilter_threshold_sigma
        )
        if len(solns) < before:
            logger.debug(
                f"IOD pre-filter: kept {len(solns)}/{before} " f"candidates at {prefilter_threshold_sigma}σ"
            )

    assist_ephem = get_ephem(cache_dir)

    # Multi-root picker. Fit every IOD candidate on the primary segment
    # at the cheap screening budget, pick the best converged root, and
    # only fall back to the full LM budget if nothing converged at the
    # cheap tier. Gauss's polynomial gives up to 8 real roots; historic
    # do_fit committed to solns[0] (largest r), which is often a
    # phantom outer-SS solution for NEO-like targets.
    #
    # During this loop we select IAS15 adaptive_mode=2 so phantom roots
    # whose trajectories pass close to Earth can't tie up the
    # integrator for minutes (100-1000× wallclock blowup observed on
    # diagnostic/scan with the legacy controller). The newer controller
    # steps through close encounters efficiently with no accuracy cost.
    # The setting is restored on every exit path.
    #
    # Each LM call dispatches through _run_fit so the picker honors the
    # selected engine. The screen/full iteration budgets apply to the
    # Cartesian engine; the BK-native engine uses its own internal cap.
    saved_mode = get_ias15_adaptive_mode()
    if picker_ias15_adaptive_mode >= 0:
        set_ias15_adaptive_mode(picker_ias15_adaptive_mode)

    obs = [observations[i] for i in seq[0]]

    # Order the candidates by how expensive they are to integrate, not by the
    # order the polynomial produced them (layup#465). A root whose trajectory
    # grazes the Earth makes the integrator resolve the encounter and can
    # consume the entire fit budget on its own; on short main-belt arcs that
    # root is the degenerate Earth-orbit branch and is spurious. Fit the rest
    # first and only come back to it if nothing else converged -- deferred,
    # never discarded, because for a genuine near-Earth object the close root
    # is the right answer.
    safe, deferred = partition_close_approach(observations, solns)
    if deferred:
        logger.debug(f"Deferring {len(deferred)}/{len(solns)} close-approach candidate(s)")

    try:
        candidates = [_run_fit(assist_ephem, soln, obs, engine, screen_iter_max, conv_frac) for soln in safe]
        x = _pick_best_root(candidates, min_r_helio_AU, obs)
        if x is None and deferred:
            candidates += [
                _run_fit(assist_ephem, soln, obs, engine, screen_iter_max, conv_frac) for soln in deferred
            ]
            x = _pick_best_root(candidates, min_r_helio_AU, obs)
        if x is None:
            candidates = [
                _run_fit(assist_ephem, soln, obs, engine, full_iter_max, conv_frac) for soln in solns
            ]
            x = _pick_best_root(candidates, min_r_helio_AU, obs)
    finally:
        set_ias15_adaptive_mode(saved_mode)

    if x is None and is_auto and len(obs) >= 3:
        # Every Gauss root (if any) failed to seed a converged LM. Fall back to
        # the BK 5-parameter linear IOD on the primary segment. BK-IOD shines on
        # distant short arcs -- exactly where Gauss's three-point geometry is
        # ill-conditioned (see bk_iod.cpp's regime-of-validity note); on the
        # diagnostic scan Gauss+BK covers ~90% of cases vs ~84% for Gauss alone.
        # Epoch convention matches do_gauss_iod's middle observation.
        logger.debug(f"All {len(solns)} Gauss roots failed; trying BK-IOD fallback")
        bk_seed = run_bk_iod(obs, float(obs[len(obs) // 2].epoch), MU_SUN)
        if bk_seed.flag == 0:
            cand = _run_fit(assist_ephem, bk_seed, obs, engine, full_iter_max, conv_frac)
            candidates.append(cand)
            if cand.flag == 0 and not _behind_observer(cand, obs):
                x = cand

    if x is None:
        # Still no convergence — surface the least-bad attempt so the caller has
        # *something* to inspect, with a flag they can detect.
        if not candidates:
            # 'auto' with zero Gauss roots and no usable BK seed: nothing to
            # surface, so return an explicit no-solution sentinel.
            x = FitResult()
            outcome.stage = STAGE_NO_CANDIDATES
            x.flag = FLAG_NO_SOLUTION
            return x
        x = min(candidates, key=lambda c: c.csq)
        logger.debug(
            f"Primary interval: no root converged " f"(best csq={x.csq:.3g}, n_roots={len(candidates)})"
        )
        # Record the fitter's own verdict first. Assigning 3 here is what used
        # to lose it: a candidate that converged and was then rejected by a gate
        # was reported as one that never converged.
        outcome.stage = STAGE_PRIMARY
        outcome.record(x)
        x.flag = FLAG_NO_ROOT_CONVERGED
        return x

    # Attempt to fit all the data, given the fit of the primary interval
    primary_x = x
    obs = observations
    x = _run_fit(assist_ephem, x, obs, engine, conv_frac=conv_frac)

    # If that failed, build up the solution slowly
    if x.flag != 0:
        obs = []
        # Restart from the first IOD seed, or the converged primary fit when
        # there were no IOD candidates (the iod='auto' BK-IOD fallback path).
        x = solns[0] if solns else primary_x
        for i, sq in enumerate(seq):
            obs += [observations[i] for i in sq]
            logger.debug(f"Incremental fit segment {i} of {len(seq)} " f"(n_obs={len(obs)})")
            x = _run_fit(assist_ephem, x, obs, engine, conv_frac=conv_frac)
            if x.flag != 0:
                outcome.stage = STAGE_BUILDUP
                outcome.record(x)
                x.flag = FLAG_BUILDUP_FAILED
                break
            logger.debug(f"Result `state`: {x.state}")
            logger.debug(f"Epoch: {x.epoch}, CSQ: {x.csq}, ndof: {x.ndof}, num obs: {len(obs)}")
    else:
        logger.debug(f"Result `state`: {x.state}")
        logger.debug(f"Epoch: {x.epoch}, CSQ: {x.csq}, ndof: {x.ndof}, num obs: {len(obs)}")

    # Only the paths that reach here without having already recorded -- a clean
    # fit, or a build-up that completed every segment. The early-return paths
    # above recorded the fitter's verdict *before* overwriting `flag`, so
    # re-reading it here would replace that verdict with the driver's marker.
    if outcome.stage == STAGE_NOT_ATTEMPTED:
        outcome.stage = STAGE_COMPLETE
        outcome.record(x)
    return x


def do_other_fit(iod: str):
    """This is a place holder function for future IOD implememtations that require
    more significant data manipulation."""
    raise ValueError(f"The IOD, {iod} is not supported. Please use a supported IOD.")


# Minimum observational arc (in days) generally needed to constrain an orbit.
# Below this the fit is essentially unconstrained, so a failure is most likely a
# too-short baseline rather than anything wrong with the data.
_MIN_ARC_DAYS = 1.0


def _warn_if_short_arc(jds, obj_id):
    """Emit a helpful warning when a failed fit is likely caused by too short an
    observational arc (less than ~24 hours / a single night).

    See issue #312: an orbit fit needs a baseline of more than 24 hours, so when
    a fit fails on a sub-day arc we tell the user the likely cause rather than
    leaving them with an opaque failure.
    """
    if jds is None or len(jds) == 0:
        return
    arc_days = float(np.max(jds) - np.min(jds))
    if arc_days < _MIN_ARC_DAYS:
        logger.warning(
            f"Orbit fit failed for {obj_id}: the observations span only "
            f"{arc_days * 24.0:.1f} hours.  Constraining an orbit generally requires "
            f"a baseline of more than ~24 hours (more than a single night of observations)."
        )


# Tolerance for reporting a warm-start fit at its guess epoch: the orbit carried
# there must fit the observations as well as it did inside the arc, with
# chi-square equal to within this fraction. A round trip (arc -> guess epoch ->
# arc) is not a sufficient test: an integration can retrace its own path to
# 0.01 sigma while the state it passes through at the guess epoch fits the
# observations much worse.
_EPOCH_CHI2_REL = 1e-3


def _astrometric_chi2(ephem, fit, observations):
    """Chi-square of the orbit ``fit`` on ``observations``, at the fit's epoch.

    Uses the fit's own weights (``ra_unc``, ``dec_unc``). Returns None if any
    observation is not plain astrometry: ``residuals_at_state`` returns only the
    two sky-plane residuals, so radar and streak-rate terms cannot be counted.
    """
    from layup.routines import AstrometryObservation

    if not all(isinstance(o.observation_type, AstrometryObservation) for o in observations):
        return None
    rows = residuals_at_state(ephem, fit, list(observations), np.zeros((6, 6)))
    return float(sum((r[0] / o.ra_unc) ** 2 + (r[1] / o.dec_unc) ** 2 for o, r in zip(observations, rows)))


def _warm_start_fit(ephem, guess, observations, fit_epoch="auto", conv_frac=0.0):
    """Fit from an initial guess, at an epoch inside the observed arc.

    A warm start inherits the epoch of its initial guess, which is often a
    catalogue epoch far from the observations. There the problem is badly
    conditioned: the fit makes slow progress down a long curved valley and can
    reach the iteration limit well short of the minimum. With
    ``fit_epoch="auto"`` and a guess epoch outside the observed arc, the guess is
    propagated to the epoch of the middle observation, fitted there, and the
    converged state and covariance are propagated back to the guess epoch.

    The result is reported at the guess epoch only if the orbit carried there
    fits the observations as well as the fit inside the arc: its chi-square must
    equal the arc fit's to within ``_EPOCH_CHI2_REL``. Otherwise, and whenever
    the observations include radar or streaks (whose chi-square terms cannot be
    evaluated here), it is reported at the arc epoch, which the
    ``epochMJD_TDB`` column states. If the fit inside the arc does not converge,
    the guess is also fitted at its own epoch, as with ``fit_epoch="guess"``. That
    fit is returned if it converges. If it does not converge either, the fit
    inside the arc is returned, unconverged and at the arc epoch, because a caller
    that iterates (for example, an outlier-rejection loop) makes better progress
    from there than from the guess epoch.
    """
    if fit_epoch not in ("auto", "guess"):
        raise ValueError(f"fit_epoch must be 'auto' or 'guess', got {fit_epoch!r}")

    times = sorted(o.epoch for o in observations)
    outside = not (times[0] <= guess.epoch <= times[-1])
    if fit_epoch == "guess" or not outside:
        return run_from_vector_with_initial_guess(ephem, guess, observations, conv_frac=conv_frac)

    t_arc = times[len(times) // 2]
    seed, _ = propagate_state(ephem, guess, t_arc)
    if seed.flag != 0:
        logger.debug("Could not move the guess into the arc; fitting at the guess epoch.")
        return run_from_vector_with_initial_guess(ephem, guess, observations, conv_frac=conv_frac)
    seed.flag = 0  # the guess was converged (flag 0); propagation keeps that meaning

    res = run_from_vector_with_initial_guess(ephem, seed, observations, conv_frac=conv_frac)
    if res.flag != 0:
        logger.debug("Fit inside the arc did not converge (flag %d); fitting at the guess epoch.", res.flag)
        at_guess = run_from_vector_with_initial_guess(ephem, guess, observations, conv_frac=conv_frac)
        if at_guess.flag == 0:
            return at_guess
        logger.info(
            "Neither the fit inside the arc (flag %d) nor the fit at the guess epoch (flag %d) "
            "converged; returning the fit inside the arc, at MJD %.5f.",
            res.flag,
            at_guess.flag,
            res.epoch - 2400000.5,
        )
        return res

    back, _ = propagate_state(ephem, res, guess.epoch)
    if back.flag == 0:
        chi2_arc = _astrometric_chi2(ephem, res, observations)
        if chi2_arc is not None:
            chi2_back = _astrometric_chi2(ephem, back, observations)
            if abs(chi2_back - chi2_arc) <= _EPOCH_CHI2_REL * max(chi2_arc, np.finfo(float).tiny):
                return back
    logger.info(
        "The orbit carried to the guess epoch does not fit the observations as well as the fit "
        "inside the arc, or cannot be checked; reporting the fit at the arc epoch (MJD %.5f) "
        "instead of MJD %.5f.",
        res.epoch - 2400000.5,
        guess.epoch - 2400000.5,
    )
    return res


def _orbitfit(
    data,
    cache_dir: str,
    primary_id_column_name: str,
    initial_guess=None,
    bias_dict: dict = None,
    sort_array: bool = True,
    weight_data=False,  # bool (Veres 2017) or "supplied" (rmsRA/rmsDec columns)
    iod: str = "auto",
    engine: str = "cartesian",
    fit_nongrav: bool = False,
    nongrav_auto_thresholds=None,
    nongrav_gr=None,
    per_arc: bool = False,
    skip_unchanged: bool = False,
    conv_frac: float = 0.0,
    fit_epoch: str = "auto",
):
    """This function will contain all of the calls to the c++ code that will
    calculate an orbit given a set of observations. Note that all observations
    should correspond to the same object.

    This is function that is passed to the parallelizer.

    Parameters
    ----------
    data : numpy structured array
        The object data to derive an orbit for
    cache_dir : str
        The directory where the required orbital files are stored
    primary_id_column_name : str
        The name of the primary identifier column for the objects.
    initial_guess : numpy structured array
        Optional guess data to use for the orbit fit. Default is None.
    bias_dict : dict
        A dictionary containing bias corrections for different catalogs.
    sort_array : bool
        Whether to sort the observations by obstime before processing. Default is True.
    weight_data : bool or str
        Astrometric weighting. ``False`` (default) leaves the built-in default
        uncertainty. ``True`` applies the Veres 2017 model (observation code, date,
        catalog, program). ``"supplied"`` uses the per-observation ``rmsRA`` /
        ``rmsDec`` columns (arcseconds) directly -- e.g. ADES-reported
        uncertainties, or an external weighting model such as era-based historical
        weighting for old comet apparitions (a row with a NaN/nonpositive value
        falls back to the default).
    iod : str
        The IOD used to generate an initial guess orbit. Supports 'gauss'
        and 'auto'  (Gauss with BK-IOD fallback).
        Default is 'auto'.
    fit_epoch : str
        Where a warm start (``initial_guess``) is fitted. ``'auto'`` (default):
        a guess whose epoch lies outside the observed arc is fitted at the
        middle observation and reported at the guess epoch when the orbit there
        fits the observations as well (see ``_warm_start_fit``). ``'guess'``: always fit at the
        guess epoch. Not applied to non-gravitational fits, whose propagation
        would need the non-gravitational parameters.
    """
    # Fitting non-gravitational params (issue #351) uses the joint state+nongrav
    # LM, which only the Cartesian engine supports; the BK-native engine assumes a
    # 6D state. Override with a warning, mirroring the radar path.
    auto_nongrav = isinstance(fit_nongrav, str) and fit_nongrav.strip().lower() == "auto"
    if auto_nongrav:
        # 'auto' selects the non-grav model per object (issue #357); the schema
        # carries all of A1/A2/A3 and each row reports only the adopted params.
        nongrav_mask, nongrav_names = 0, ["A1", "A2", "A3"]
    else:
        nongrav_mask, nongrav_names = _parse_nongrav(fit_nongrav)
    if (nongrav_mask or auto_nongrav) and engine != "cartesian":
        logger.warning("Non-gravitational fitting requires engine='cartesian'; overriding %r.", engine)
        engine = "cartesian"

    # Per-arc (piecewise-constant) non-grav amplitudes need an explicit non-grav
    # mask (which params to split per apparition); it is meaningless for a
    # gravity-only or 'auto'-selected fit. Ignore with a warning otherwise.
    if per_arc and not nongrav_mask:
        logger.warning("per_arc=True requires an explicit fit_nongrav mask (e.g. 'A1A2A3'); ignoring.")
        per_arc = False

    _RESULT_DTYPES = _get_result_dtypes(primary_id_column_name, nongrav_names, per_arc=per_arc)
    if len(data) == 0:
        return np.array([], dtype=_RESULT_DTYPES)

    if primary_id_column_name not in data.dtype.names:
        raise ValueError(f"Column {primary_id_column_name} not found in requested data to orbit fit.")
    if initial_guess is not None:
        if primary_id_column_name not in initial_guess.dtype.names:
            raise ValueError(f"Column {primary_id_column_name} not found in intial guess data to orbit fit.")
        # Filter the initial guess data to only include the row for this current object.
        initial_guess = initial_guess[
            initial_guess[primary_id_column_name] == data[primary_id_column_name][0]
        ]
        obj_id = data[primary_id_column_name][0]
        if len(initial_guess) == 0:
            # An object new since the guess file was written (for example,
            # yesterday's results used as guesses for today's observations) is
            # fitted from scratch, like one whose guess comes from a failed fit.
            # It must not abort the whole run.
            logger.info(f"No initial guess for {obj_id}. Using default initial guess.")
            initial_guess = None
        else:
            if len(initial_guess) > 1:
                # Several rows for one object: use the first converged one.
                converged = initial_guess[initial_guess["flag"] == 0]
                logger.warning(
                    f"Initial guess data has {len(initial_guess)} rows for {obj_id}. "
                    f"Using the first{' converged' if len(converged) else ''} one."
                )
                initial_guess = converged[:1] if len(converged) else initial_guess[:1]
            if initial_guess["flag"][0] != 0:
                logger.debug("Initial guess data is from a failed run. Using default initial guess.")
                initial_guess = None

    if not _is_valid_data(data):  # checks data being supplied to c++ code is valid
        output = create_empty_result(id=data[primary_id_column_name][0], dtypes=_RESULT_DTYPES)
    else:
        # sort the observations by the obstime if specified by the user
        if sort_array:
            data = np.sort(data, order="obsTime", kind="mergesort")

        # Check if certain columns are present in the data
        column_names = data.dtype.names
        astcat_column_present = "astCat" in column_names
        program_column_present = "program" in column_names
        position_rates_columns_present = all(col in column_names for col in ["raRate", "decRate"])
        rate_unc_columns_present = all(col in column_names for col in ["rmsRArate", "rmsDecrate"])
        astrom_unc_columns_present = all(col in column_names for col in ["rmsRA", "rmsDec"])
        radar_columns_present = any(col in column_names for col in ["delay", "doppler"])

        # Fingerprint the raw observation set (issue #419), before any in-place
        # debiasing mutates ra/dec, so it reflects what was reported.
        nobs_fit, obs_hash = _obs_fingerprint(data, column_names)

        # Lever 1 (skip-unchanged): if a prior converged fit for this object was
        # built from the identical observation set, carry it forward verbatim
        # instead of re-fitting. ``initial_guess`` has already been filtered to
        # this object and reset to None when its flag != 0, so a match here is a
        # successful prior fit over the same obs. Requires the prior catalog to
        # carry the fingerprint columns; otherwise this never triggers and we fit.
        if (
            skip_unchanged
            and initial_guess is not None
            and "obs_hash" in initial_guess.dtype.names
            and "nobs_fit" in initial_guess.dtype.names
            and int(initial_guess["nobs_fit"][0]) == nobs_fit
            and str(initial_guess["obs_hash"][0]) == obs_hash
        ):
            return _carry_forward_result(initial_guess, _RESULT_DTYPES)

        # Accommodate occultation measurements. These are rows whose "ra" and "dec"
        # are blank (NaN) and that carry the occulted star's position. Their ra and
        # dec are filled from "raStar", "decStar", "deltaRA", and "deltaDec". Radar rows have no ra/dec and are skipped.
        for d in data:
            if radar_columns_present and _is_radar(d, column_names):
                continue
            if _is_occultation(d):
                d = _use_star_astrometry(d)

        # bias_dict will be a dictionary when the debias flag is set to True.
        if bias_dict is not None:
            if not astcat_column_present:
                # Without a star catalog per observation there is no bias to look
                # up, so debiasing would quietly do nothing. Say so rather than
                # return astrometry the caller believes was corrected.
                logger.warning(
                    "Debiasing was requested but the data has no astCat column, so no "
                    "star-catalog bias can be applied. The astrometry is unchanged."
                )
            for d in data:
                if radar_columns_present and _is_radar(d, column_names):
                    continue  # debiasing is an astrometric (ra/dec) correction
                d["ra"], d["dec"] = debias(
                    ra=d["ra"],
                    dec=d["dec"],
                    epoch_jd_tdb=convert_tdb_date_to_julian_date(d["obsTime"], cache_dir),
                    catalog=d["astCat"] if astcat_column_present else None,
                    bias_dict=bias_dict,
                )

        # Convert the astrometry data to a list of Observations
        # Reminder to label the units.  Within an Observation struct,
        # and internal to the C++ code in general, we are using
        # radians.
        observations = []
        for d in data:
            if radar_columns_present and _is_radar(d, column_names):
                o = _radar_observation(
                    d[primary_id_column_name],
                    d,
                    convert_tdb_date_to_julian_date(d["obsTime"], cache_dir),  # JD TDB
                    column_names,
                )
                observations.append(o)
                continue
            if position_rates_columns_present and (not np.isnan(d["raRate"]) and not np.isnan(d["decRate"])):
                # Rate uncertainties (rmsRArate/rmsDecrate) share raRate's
                # arcsec/hour units; convert to rad/day. Absent -> C++ default.
                streak_rate_unc = {}
                if (
                    rate_unc_columns_present
                    and not np.isnan(d["rmsRArate"])
                    and not np.isnan(d["rmsDecrate"])
                ):
                    streak_rate_unc["ra_rate_unc"] = abs(d["rmsRArate"]) * ARCSEC_PER_HOUR_TO_RAD_PER_DAY
                    streak_rate_unc["dec_rate_unc"] = abs(d["rmsDecrate"]) * ARCSEC_PER_HOUR_TO_RAD_PER_DAY
                o = Observation.from_streak_with_id(
                    str(d[primary_id_column_name]),
                    d["ra"] * np.pi / 180.0,
                    d["dec"] * np.pi / 180.0,
                    # arcsec/hour (great-circle) -> rad/day; raRate already
                    # carries the cos(Dec) factor (see module constant above).
                    d["raRate"] * ARCSEC_PER_HOUR_TO_RAD_PER_DAY,
                    d["decRate"] * ARCSEC_PER_HOUR_TO_RAD_PER_DAY,
                    convert_tdb_date_to_julian_date(d["obsTime"], cache_dir),  # Convert obstime to JD TDB
                    [d["x"], d["y"], d["z"]],  # Barycentric position
                    [d["vx"], d["vy"], d["vz"]],  # Barycentric velocity
                    **streak_rate_unc,
                )
            else:
                o = Observation.from_astrometry_with_id(
                    str(d[primary_id_column_name]),
                    d["ra"] * np.pi / 180.0,
                    d["dec"] * np.pi / 180.0,
                    convert_tdb_date_to_julian_date(d["obsTime"], cache_dir),  # Convert obstime to JD TDB
                    [d["x"], d["y"], d["z"]],  # Barycentric position
                    [d["vx"], d["vy"], d["vz"]],  # Barycentric velocity
                )

            # Astrometric weighting. ``weight_data="supplied"`` uses the per-obs
            # rmsRA/rmsDec columns (arcsec) directly -- e.g. ADES-reported
            # uncertainties, or an external weighting model such as era-based
            # historical weighting for old comet apparitions. ``weight_data=True``
            # uses the Veres 2017 model; ``False`` leaves the C++ default. Supplied
            # takes precedence; a NaN/nonpositive supplied value on a row falls
            # back to the C++ default for that row.
            if isinstance(weight_data, str) and weight_data.lower() == "supplied":
                if not astrom_unc_columns_present:
                    raise ValueError('weight_data="supplied" requires rmsRA and rmsDec columns (arcsec).')
                if np.isfinite(d["rmsRA"]) and d["rmsRA"] > 0:
                    o.ra_unc = abs(d["rmsRA"]) * np.pi / (180.0 * 3600.0)
                if np.isfinite(d["rmsDec"]) and d["rmsDec"] > 0:
                    o.dec_unc = abs(d["rmsDec"]) * np.pi / (180.0 * 3600.0)
            elif weight_data:
                # astrometric_uncertainty_Veres2017 returns the astrometric uncertainty in
                # ARCSECONDS (per its docstring), but Observation.ra_unc /
                # dec_unc are stored in RADIANS.  Convert at the assignment.
                sigma_arcsec = astrometric_uncertainty_Veres2017(
                    obsCode=d["stn"],
                    jd_tdb=convert_tdb_date_to_julian_date(d["obsTime"], cache_dir),
                    catalog=d["astCat"] if astcat_column_present else None,
                    program=d["program"] if program_column_present else None,
                )
                sigma_rad = sigma_arcsec * np.pi / (180.0 * 3600.0)

                o.ra_unc = sigma_rad
                o.dec_unc = sigma_rad

            observations.append(o)

        # Radar delay/Doppler rows use the variable-row packing, which only the
        # Cartesian engine supports; the BK-native engine assumes 2 rows per
        # observation and would silently drop them.
        if radar_columns_present and engine != "cartesian":
            logger.warning(
                "Radar (delay/Doppler) observations require engine='cartesian'; overriding %r.",
                engine,
            )
            engine = "cartesian"

        # if cache_dir is not provided, use the default os_cache
        if cache_dir is None:
            kernels_loc = str(default_cache_dir())
        else:
            kernels_loc = str(cache_dir)

        jds = convert_tdb_date_to_julian_date(data["obsTime"])
        sequence = _build_sequence(jds, sep_dt=90.0)

        # Perform the orbit fitting
        outcome = FitOutcome()
        if initial_guess is None or initial_guess["flag"] != 0:
            if iod.lower() in ["gauss", "auto", "herget"]:
                res = do_fit(
                    observations=observations,
                    seq=sequence,
                    cache_dir=kernels_loc,
                    iod=iod.lower(),
                    engine=engine,
                    outcome=outcome,
                    conv_frac=conv_frac,
                )
            else:
                res = do_other_fit(iod=iod.lower())
        else:
            guess_to_use = parse_fit_result(initial_guess)
            # The epoch move propagates gravity-only, so it is not used when
            # non-gravitational parameters are fitted.
            res = _warm_start_fit(
                get_ephem(kernels_loc),
                guess_to_use,
                observations,
                fit_epoch="guess" if (nongrav_mask or auto_nongrav) else fit_epoch,
                conv_frac=conv_frac,
            )
            # This path does not run the staged pipeline, so there is no
            # intermediate state to have observed; report what the flag allows.
            outcome = FitOutcome.from_flag(res.flag)

        # Non-gravitational params (issue #351): once the 6-parameter orbit has
        # converged, refine it jointly with the requested non-grav params, seeded
        # from that solution. They are weakly constrained on short arcs, so if the
        # joint fit is degenerate (flag 6) or fails to converge we keep the
        # 6-parameter result and report the params as NaN (graceful guard).
        if auto_nongrav and res.flag == 0:
            # Adopt the most parsimonious statistically-warranted non-grav model,
            # or keep the gravity-only fit (issue #357).
            res = _select_nongrav_auto(
                get_ephem(kernels_loc),
                res,
                observations,
                nongrav_auto_thresholds or _AUTO_DEFAULT_THRESHOLDS,
                gofr=nongrav_gr,
                conv_frac=conv_frac,
            )
        elif nongrav_mask and res.flag == 0:
            res_ng = run_from_vector_with_initial_guess(
                get_ephem(kernels_loc),
                res,
                observations,
                nongrav_mask=nongrav_mask,
                gofr=_gofr_arg(nongrav_gr),
                per_arc=per_arc,
                conv_frac=conv_frac,
            )
            if res_ng.flag == 0:
                res = res_ng
            else:
                # Not silent: the caller asked for a non-grav fit and is getting a
                # gravity-only one, with the parameters reported as NaN and a flag
                # of 0 that refers to the gravity fit. Name the flag the joint fit
                # actually returned -- 6 is a weakly-constrained solution, not a
                # failure to converge, and 2 is an acceptable-step fit rejected on
                # chi-square.
                logger.warning(
                    "Non-grav refinement returned flag %d; keeping the 6-parameter "
                    "solution and reporting the non-grav parameters as NaN.",
                    res_ng.flag,
                )

        # The non-grav refinement above can replace `res`, so take the check
        # verdicts from whatever is actually being returned.
        outcome.record(res)

        # Physical plausibility. Applied here, to the result the caller is about
        # to receive, rather than per candidate: the driver above runs one fit
        # per initial-orbit candidate and reads a non-zero flag as "this
        # candidate failed", so a verdict set per candidate is retried away.
        if res.flag == FLAG_CONVERGED and _implausible_excess_speed(res.state):
            outcome.failed_physical = True
            res.flag = FLAG_IMPLAUSIBLE_ORBIT

        # Populate our output structured array with the orbit fit results
        success = res.flag == 0
        # The chi-square is reported whenever the fitter produced one, not only
        # when the fit was accepted. A fit rejected *on* chi-square otherwise
        # discards the number that explains the rejection, and a stage marker
        # (3, 4) hides the lowest chi-square do_fit reached.
        has_csq = res.flag not in NO_CSQ_FLAGS
        if not success:
            _warn_if_short_arc(jds, data[primary_id_column_name][0])
        cov_matrix = tuple(res.cov[i] for i in range(36)) if success else (np.nan,) * 36
        nongrav_cov_cols = _nongrav_cov_row(res, nongrav_names, success, per_arc)
        nongrav_cols = ()
        if nongrav_names:
            # Report each parameter only if it was actually adopted (its bit is set
            # in the fit's nongrav_mask); for 'auto' that is the selected subset.
            fitted_mask = getattr(res, "nongrav_mask", 0) if success else 0
            nongrav_cols = tuple(
                v
                for n in nongrav_names
                for v in (
                    (getattr(res, n.lower()) if (fitted_mask & _NONGRAV_BITS[n]) else np.nan),
                    (getattr(res, n.lower() + "_unc") if (fitted_mask & _NONGRAV_BITS[n]) else np.nan),
                )
            )
        # Later-arc amplitudes (comet linkage): the C++ result reports them in the
        # _arc2 fields only when per_arc fitting was on and converged.
        per_arc_cols = ()
        if per_arc:
            per_arc_on = success and getattr(res, "per_arc", False)
            per_arc_cols = tuple(
                v
                for n in nongrav_names
                for v in (
                    (
                        getattr(res, n.lower() + "_arc2")
                        if (per_arc_on and fitted_mask & _NONGRAV_BITS[n])
                        else np.nan
                    ),
                    (
                        getattr(res, n.lower() + "_arc2_unc")
                        if (per_arc_on and fitted_mask & _NONGRAV_BITS[n])
                        else np.nan
                    ),
                )
            )
        output = np.array(
            [
                (
                    data[primary_id_column_name][0],
                    (res.csq if has_csq else np.nan),
                    res.ndof,
                )
                + (tuple(res.state[i] for i in range(6)) if success else (np.nan,) * 6)  # Flat state vector
                + (
                    ((res.epoch - 2400000.5) if success else np.nan),
                    res.niter,
                    res.method,
                    res.flag,
                    ("BCART_EQ" if success else "NONE"),  # The base format returned by the C++ code
                )
                + cov_matrix  # Flat covariance matrix
                + outcome.as_row(res.flag)  # the outcome columns
                + nongrav_cov_cols  # joint covariance + g(r), when fit_nongrav
                + nongrav_cols  # non-grav params + uncertainties (issue #351), when fit_nongrav
                + per_arc_cols  # later-arc amplitudes (comet linkage), when per_arc
                + (obs_hash, nobs_fit)  # obs fingerprint (issue #419)
            ],
            dtype=_RESULT_DTYPES,
        )

    return output


def orbitfit(
    data,
    cache_dir: str,
    initial_guess=None,
    num_workers=1,
    primary_id_column_name="provID",
    debias=False,
    weight_data=False,
    iod="auto",
    engine="cartesian",
    fit_nongrav=False,
    nongrav_auto_thresholds=None,
    nongrav_gr=None,
    per_arc=False,
    skip_unchanged=False,
    configs=None,
    conv_frac=0.0,
    fit_epoch="auto",
):
    """This is the function that you would call interactively. i.e. from a notebook

    Parameters
    ----------
    data : numpy structured array
        The object data to derive an orbit for
    cache_dir : str
        The directory where the required orbital files are stored
    initial_guess : numpy structured array
        Optional initial guess data to use for the orbit fit. Default is None.
    num_workers : int
        The number of workers to use for parallel processing. Default is 1
    primary_id_column_name : str
        The name of the primary identifier column for the objects. Default is "provID".
    debias : bool
        Whether to apply debiasing corrections to the observations. Default is False.
    weight_data : bool or str
        Astrometric weighting. ``False`` (default) leaves the built-in default
        uncertainty. ``True`` applies the Veres 2017 model (observation code, date,
        catalog, program). ``"supplied"`` uses the per-observation ``rmsRA`` /
        ``rmsDec`` columns (arcseconds) directly -- e.g. ADES-reported
        uncertainties, or an external weighting model such as era-based historical
        weighting for old comet apparitions (a row with a NaN/nonpositive value
        falls back to the default).
    iod : str
        The IOD used to generate an initial guess orbit. Supports 'gauss'
        and 'auto' (Gauss with BK-IOD fallback).
        Default is 'auto'.
    fit_nongrav : bool | str | iterable of str
        Which non-gravitational Marsden parameters to fit after the 6-parameter
        orbit converges. ``False`` (default) fits none; ``True`` fits A2 (the
        transverse Yarkovsky term, the common asteroid case); a string or iterable
        naming params -- e.g. ``"A2"``, ``"A1A2A3"``, ``["A1", "A3"]`` -- selects a
        subset of A1 (radial), A2 (transverse), A3 (normal). ``"auto"`` selects the
        model adaptively per object (issue #357): the gravity-only fit is kept
        unless its reduced chi-square is unacceptable, in which case the most
        parsimonious non-grav model that is well-conditioned and statistically
        significant is adopted (the A1/A2/A3 columns are all present, with only the
        adopted params filled and the rest NaN). For each fitted param an ``a{n}``
        value and ``a{n}_unc`` 1-sigma column (au/day^2) are added to the result,
        with the rest of the joint covariance: ``cov_0_a{n}`` .. ``cov_5_a{n}``
        (covariance with the state, always in the BCART_EQ basis), ``cov_a{n}_a{m}``
        for each pair of fitted params, and the g(r) law (``gr_alpha`` .. ``gr_r0``).
        ``predict`` and ``propagate`` use them, so predicted uncertainties include
        the non-grav params and their correlation with the state.
        Cartesian engine only; params weakly constrained on short arcs are reported
        as NaN (issue #351).
    nongrav_auto_thresholds : NongravAutoThresholds, optional
        Decision thresholds used when ``fit_nongrav="auto"`` -- how unacceptable the
        gravity-only fit must be before a non-grav is tried, and how large the
        chi-square drop and per-parameter significance must be to adopt one. Default
        (``None``) uses the standard thresholds; pass a customized
        ``NongravAutoThresholds`` to tune. Ignored unless ``fit_nongrav="auto"``.
    nongrav_gr : sequence of float, optional
        The non-gravitational g(r) sublimation law as ``[alpha, nm, nn, nk, r0]`` in
        ASSIST's parameterization ``g(r) = alpha*(r/r0)^-nm*(1+(r/r0)^nn)^-nk``.
        Default (``None``) is the asteroidal inverse-square law ``(r/r0)^-2`` used by
        Yarkovsky A2 fits. For a comet, pass ``constants.MARSDEN_1973_GOFR``, the
        standard water-ice law. Applies to any non-grav fit (explicit or ``"auto"``).
    per_arc : bool, optional
        Fit piecewise-constant *per-apparition* non-grav amplitudes (comet
        linkage). The state and ``g(r)`` are shared, but observations before the
        fit epoch (the earlier arc) and after it (the later arc) each get their own
        ``[A1,A2,A3]``. Requires an explicit ``fit_nongrav`` mask and an
        ``initial_guess`` whose epoch sits between the two apparitions. The output
        adds ``a{1,2,3}_arc2`` columns for the later arc; the base ``a{1,2,3}``
        columns then hold the earlier arc. Default False.
    skip_unchanged : bool
        Incremental / steady-state mode (issue #419). When True and ``initial_guess``
        is a prior result catalog carrying the ``obs_hash`` fingerprint columns, any
        object whose observation set is byte-for-byte unchanged since that catalog is
        carried forward verbatim instead of re-fitting. Objects with changed obs are
        re-fit, warm-started from the prior state when available. Default False (every
        object is fit). The output always carries the ``obs_hash``/``nobs_fit``
        columns so it can seed the next cycle.
    fit_epoch : str
        Where a warm start is fitted. ``'auto'`` (default): when the initial
        guess's epoch lies outside the observed arc, the fit is done at the
        middle observation, where it is well conditioned, and the result is
        propagated back to the guess epoch if the orbit there fits the
        observations as well;
        otherwise it is reported at the arc epoch (see ``epochMJD_TDB``).
        ``'guess'``: always fit at the guess epoch. Non-gravitational fits
        always use ``'guess'``.
    """

    # Incremental / steady-state pre-filter (issue #419). Before any per-obs
    # ephemeris or observatory setup, drop objects whose observation set is
    # unchanged since the prior catalog and carry their stored fit forward
    # verbatim. This is where the steady-state throughput win comes from -- a
    # skipped object costs one fingerprint hash, not a fit. Changed objects fall
    # through and are re-fit below, warm-started from the prior state via
    # ``initial_guess`` (which is retained for exactly that purpose).
    carried_forward = None
    if (
        skip_unchanged
        and initial_guess is not None
        and "obs_hash" in getattr(initial_guess, "dtype", np.dtype([])).names
    ):
        data, carried_forward = _partition_unchanged(data, initial_guess, primary_id_column_name, fit_nongrav)
        if len(data) == 0:  # everything unchanged -> nothing to fit
            return carried_forward

    layup_observatory = LayupObservatory(cache_dir=cache_dir, configs=configs)

    # The units of et are seconds (from J2000). This new column is used by
    # data_processing_utilities.obscodes_to_barycentric.
    et_col = np.array([spice.str2et(row["obsTime"]) for row in data], dtype="<f8")
    data = rfn.append_fields(data, "et", et_col, usemask=False, asrecarray=True)

    pos_vel = layup_observatory.obscodes_to_barycentric(data)
    data = rfn.merge_arrays([data, pos_vel], flatten=True, asrecarray=True, usemask=False)

    # Radar (delay/Doppler) observations need the barycentric observer
    # acceleration for the two-leg light-time model; compute it only when radar
    # columns are present so optical/streak fits are unaffected.
    if any(col in data.dtype.names for col in ("delay", "doppler")):
        data = _append_observer_acceleration(data, layup_observatory)
        data = _append_transmitter_state(data, layup_observatory, id_column=primary_id_column_name)

    bias_dict = None
    if debias:
        bias_dict = generate_bias_dict(cache_dir)

    fitted = process_data_by_id(
        data,
        num_workers,
        _orbitfit,
        primary_id_column_name=primary_id_column_name,
        cache_dir=cache_dir,
        initial_guess=initial_guess,
        bias_dict=bias_dict,
        weight_data=weight_data,
        iod=iod,
        engine=engine,
        fit_nongrav=fit_nongrav,
        nongrav_auto_thresholds=nongrav_auto_thresholds,
        nongrav_gr=nongrav_gr,
        per_arc=per_arc,
        skip_unchanged=skip_unchanged,
        conv_frac=conv_frac,
        fit_epoch=fit_epoch,
    )
    # Re-attach objects carried forward unchanged by the #419 pre-filter.
    if carried_forward is not None and len(carried_forward):
        return np.concatenate([fitted, carried_forward])
    return fitted


def _observations_for_update(
    data, cache_dir, weight_data=False, bias_dict=None, primary_id_column_name="provID"
):
    """Augment one object's observations with the observer barycentric state and
    build the C++ ``Observation`` list, mirroring ``orbitfit()``'s preprocessing.

    Supports optical astrometry and streak (rate) rows -- the observation kinds a
    steady-state catalog update sees. (Radar/occultation are not yet handled by
    the sequential path; the driver's full-refit fallback covers them.)
    """
    DEG = np.pi / 180.0
    kernels_loc = str(default_cache_dir()) if cache_dir is None else str(cache_dir)
    observatory = LayupObservatory(cache_dir=cache_dir)

    et = np.array([spice.str2et(row["obsTime"]) for row in data], dtype="<f8")
    data = rfn.append_fields(data, "et", et, usemask=False, asrecarray=True)
    pos_vel = observatory.obscodes_to_barycentric(data)
    data = rfn.merge_arrays([data, pos_vel], flatten=True, asrecarray=True, usemask=False)

    column_names = data.dtype.names
    astcat = "astCat" in column_names
    program = "program" in column_names
    rates_present = all(c in column_names for c in ("raRate", "decRate"))
    rate_unc_present = all(c in column_names for c in ("rmsRArate", "rmsDecrate"))

    if bias_dict is not None:
        for d in data:
            d["ra"], d["dec"] = debias(
                ra=d["ra"],
                dec=d["dec"],
                epoch_jd_tdb=convert_tdb_date_to_julian_date(d["obsTime"], kernels_loc),
                catalog=d["astCat"] if astcat else None,
                bias_dict=bias_dict,
            )

    observations = []
    for d in data:
        jd = convert_tdb_date_to_julian_date(d["obsTime"], kernels_loc)
        if rates_present and not np.isnan(d["raRate"]) and not np.isnan(d["decRate"]):
            streak_rate_unc = {}
            if rate_unc_present and not np.isnan(d["rmsRArate"]) and not np.isnan(d["rmsDecrate"]):
                streak_rate_unc["ra_rate_unc"] = abs(d["rmsRArate"]) * ARCSEC_PER_HOUR_TO_RAD_PER_DAY
                streak_rate_unc["dec_rate_unc"] = abs(d["rmsDecrate"]) * ARCSEC_PER_HOUR_TO_RAD_PER_DAY
            o = Observation.from_streak_with_id(
                str(d[primary_id_column_name]),
                d["ra"] * DEG,
                d["dec"] * DEG,
                d["raRate"] * ARCSEC_PER_HOUR_TO_RAD_PER_DAY,
                d["decRate"] * ARCSEC_PER_HOUR_TO_RAD_PER_DAY,
                jd,
                [d["x"], d["y"], d["z"]],
                [d["vx"], d["vy"], d["vz"]],
                **streak_rate_unc,
            )
        else:
            o = Observation.from_astrometry_with_id(
                str(d[primary_id_column_name]),
                d["ra"] * DEG,
                d["dec"] * DEG,
                jd,
                [d["x"], d["y"], d["z"]],
                [d["vx"], d["vy"], d["vz"]],
            )
        if weight_data:
            sigma_arcsec = astrometric_uncertainty_Veres2017(
                obsCode=d["stn"],
                jd_tdb=jd,
                catalog=d["astCat"] if astcat else None,
                program=d["program"] if program else None,
            )
            sigma_rad = sigma_arcsec * np.pi / (180.0 * 3600.0)
            o.ra_unc = sigma_rad
            o.dec_unc = sigma_rad
        observations.append(o)
    return observations


def _update_mahalanobis(prior_fit, updated_fit):
    """Mahalanobis distance of the state update in prior standard deviations:
    sqrt((x1 - x0)^T P0^-1 (x1 - x0)). This is the dimensionless size of the move
    the new observations induced, and the natural nonlinearity gate -- a large
    move means the linearization of the summarized old observations (which is
    anchored at the prior mean x0) is no longer trustworthy."""
    dx = np.array(updated_fit.state) - np.array(prior_fit.state)
    P0 = np.array(list(prior_fit.cov)).reshape(6, 6)
    try:
        return float(np.sqrt(dx @ np.linalg.solve(P0, dx)))
    except np.linalg.LinAlgError:
        return np.inf


def _old_obs_chi2(ephem, fit, old_obs):
    """Weighted chi^2 of the optical position residuals of ``old_obs`` at ``fit``'s
    state, with the same diagonal weights as the fit (1/ra_unc^2, 1/dec_unc^2).
    Rate rows of streaks and radar rows are not included."""
    rows = residuals_at_state(ephem, fit, old_obs, np.zeros((6, 6)))
    chi2 = 0.0
    for ob, r in zip(old_obs, rows):
        if type(ob.observation_type).__name__ == "RadarObservation":
            continue
        chi2 += (r[0] / ob.ra_unc) ** 2 + (r[1] / ob.dec_unc) ** 2
    return chi2


def _old_obs_quadratic_excess(ephem, prior_fit, updated_fit, old_obs):
    """How far the old observations' chi^2 at the updated state exceeds the
    quadratic model of it that the update assumes.

    The update replaces the old observations by the prior, i.e. by the quadratic
    chi2_old(x) ~ chi2_old(x0) + (x - x0)^T P0^-1 (x - x0) about the prior state x0.
    This returns chi2_old(x1) - [chi2_old(x0) + dx^T P0^-1 dx] at the updated state
    x1. It is near zero when the quadratic model holds and large when it does not,
    even when the move itself is small in prior standard deviations: on short arcs
    the old observations' chi^2 can rise by hundreds while the Mahalanobis distance
    of the move stays near sqrt(6). The cost is one residual pass over the old
    observations at each of the two states, with no iterations."""
    dx = np.array(updated_fit.state) - np.array(prior_fit.state)
    P0 = np.array(list(prior_fit.cov)).reshape(6, 6)
    try:
        quad = float(dx @ np.linalg.solve(P0, dx))
    except np.linalg.LinAlgError:
        return np.inf
    return _old_obs_chi2(ephem, updated_fit, old_obs) - (_old_obs_chi2(ephem, prior_fit, old_obs) + quad)


def _rows_not_in(data, subset):
    """Rows of ``data`` whose fit-relevant columns match no row of ``subset``."""
    sub_keys = set(_obs_row_keys(subset, subset.dtype.names))
    keys = _obs_row_keys(data, data.dtype.names)
    return data[np.array([k not in sub_keys for k in keys], dtype=bool)]


def sequential_update(
    prior,
    new_data,
    cache_dir,
    *,
    all_data=None,
    weight_data=False,
    debias_data=False,
    max_update_sigma=4.0,
    max_chi2_excess=1.0,
    iter_max=100,
    primary_id_column_name="provID",
    conv_frac=0.0,
):
    """Sequential / information-filter update of a prior orbit fit (issue #419).

    Refines ``prior`` using ONLY ``new_data`` (the newly reported observations of
    one object); the previously-fit observations enter through the prior's state
    and 6x6 covariance, which becomes the information matrix Lambda0 = P0^-1 added
    to the normal equations. To the extent the prior is locally Gaussian this
    equals a full batch refit over all observations, at the cost of integrating
    only the new ones -- the throughput win for steady-state catalog maintenance.

    Parameters
    ----------
    prior : FitResult or numpy structured array (one row)
        The prior fit (state, 6x6 covariance, epoch). A result-catalog row is
        accepted and parsed via ``parse_fit_result``.
    new_data : numpy structured array
        The new observations of this object (optical astrometry and/or streaks).
    cache_dir : str or None
        Kernel/ephemeris cache directory (None -> the default layup os_cache).
    all_data : numpy structured array, optional
        The full observation set (old + new). Required for the nonlinearity
        fallback: when the update is too large the driver refits over all_data.
    weight_data, debias_data : bool
        Apply Veres (2017) weighting / MPC debiasing to the new observations,
        matching the corresponding ``orbitfit`` options.
    max_update_sigma : float
        Nonlinearity gate. If the update moves the state more than this many prior
        standard deviations (Mahalanobis), fall back to a full refit over
        ``all_data`` when provided, else flag the result (flag=8).
    max_chi2_excess : float or None
        Second nonlinearity gate, applied when ``all_data`` is given. The old
        observations (``all_data`` minus ``new_data``) are evaluated at the prior
        and updated states. If their chi^2 at the updated state exceeds the
        quadratic prediction chi2_old(x0) + dx^T P0^-1 dx by more than this, the
        update falls back to a full refit. This catches short-arc priors whose
        chi^2 surface is far from quadratic, which the Mahalanobis gate misses.
        None disables it.
    iter_max : int
        LM iteration cap.

    Returns
    -------
    FitResult
        The updated fit. ``method`` is ``"sequential_update"`` for an accepted
        information-filter update, or ``"orbit_fit"`` when the fallback refit ran.
    """
    prior_fit = prior if isinstance(prior, FitResult) else parse_fit_result(prior)
    kernels_loc = str(default_cache_dir()) if cache_dir is None else str(cache_dir)
    ephem = get_ephem(kernels_loc)
    bias_dict = generate_bias_dict(cache_dir) if debias_data else None

    new_obs = _observations_for_update(new_data, cache_dir, weight_data, bias_dict, primary_id_column_name)
    seq = run_sequential_update(ephem, prior_fit, new_obs, iter_max)

    def _full_refit():
        if all_data is None:
            return None
        all_obs = _observations_for_update(
            all_data, cache_dir, weight_data, bias_dict, primary_id_column_name
        )
        return run_from_vector_with_initial_guess(ephem, prior_fit, all_obs, iter_max, conv_frac=conv_frac)

    # The information update did not converge (e.g. a non-positive-definite prior,
    # flag 7): fall back to a full refit if we can, else surface the failure.
    if seq.flag != 0:
        fallback = _full_refit()
        return fallback if fallback is not None else seq

    # Nonlinearity gate: a large move means the linearization is untrustworthy.
    if _update_mahalanobis(prior_fit, seq) > max_update_sigma:
        fallback = _full_refit()
        if fallback is not None:
            return fallback
        seq.flag = 8  # nonlinear update, no full-obs set supplied to refit
        return seq

    # Second gate: the old observations' chi^2 must follow the quadratic model the
    # prior stands for. Needs the old observations, so only when all_data is given.
    if max_chi2_excess is not None and all_data is not None:
        old_rows = _rows_not_in(all_data, new_data)
        if len(old_rows) > 0:
            old_obs = _observations_for_update(
                old_rows, cache_dir, weight_data, bias_dict, primary_id_column_name
            )
            if _old_obs_quadratic_excess(ephem, prior_fit, seq, old_obs) > max_chi2_excess:
                fallback = _full_refit()
                if fallback is not None:
                    return fallback
    return seq


def _obs_row_keys(data, column_names):
    """Per-observation identity keys over the fit-relevant columns (issue #419).

    Each key is the same per-row string that ``_obs_fingerprint`` hashes, so a
    row's key equals its contribution to the object's fingerprint. Used to diff a
    current observation set against the one a prior fit was built from.
    """
    cols = [c for c in _FINGERPRINT_COLUMNS if c in column_names]
    return ["\x1f".join(_fmt_fingerprint_value(d[c]) for c in cols) for d in data]


def _append_only_new_obs(current, prior_obs):
    """Return the rows of ``current`` absent from ``prior_obs`` if the change is
    append-only, else ``None``.

    Append-only means every observation the prior was fit from is still present
    (none removed or modified) -- the case the sequential update handles exactly.
    If any prior observation is gone, the summarised old-obs information no longer
    matches the current set, so the object must be fully re-fit and this returns
    ``None``.
    """
    cur_keys = _obs_row_keys(current, current.dtype.names)
    prior_keys = set(_obs_row_keys(prior_obs, prior_obs.dtype.names))
    if not prior_keys.issubset(cur_keys):
        return None  # an old observation was removed or changed -> not append-only
    mask = np.array([k not in prior_keys for k in cur_keys], dtype=bool)
    return current[mask]


def _group_by_id(data, primary_id_column_name):
    if data is None:
        return {}
    ids = data[primary_id_column_name]
    return {oid: data[ids == oid] for oid in np.unique(ids)}


def _fitresult_to_row(fit, obj_id, obs_hash, nobs_fit, dtypes):
    """Pack a FitResult (from the sequential update or its refit fallback) into one
    result-catalog row carrying the current-obs fingerprint, so the row is
    identical in shape to ``orbitfit`` output and can seed the next cycle."""
    success = fit.flag == 0
    cov = tuple(fit.cov[i] for i in range(36)) if success else (np.nan,) * 36
    row = (
        (obj_id, (fit.csq if success else np.nan), fit.ndof)
        + (tuple(fit.state[i] for i in range(6)) if success else (np.nan,) * 6)
        + (
            (fit.epoch - 2400000.5) if success else np.nan,
            fit.niter,
            fit.method,
            fit.flag,
            "BCART_EQ" if success else "NONE",
        )
        + cov
        # The sequential update does not run the staged pipeline either.
        + (FitOutcome.from_flag(fit.flag).as_row(fit.flag) if "converged" in dtypes.names else ())
        + (obs_hash, nobs_fit)
    )
    return np.array([row], dtype=dtypes)


def incremental_orbitfit(
    data,
    cache_dir,
    prior_catalog,
    *,
    prior_obs=None,
    primary_id_column_name="provID",
    weight_data=False,
    debias=False,
    max_update_sigma=4.0,
    max_chi2_excess=1.0,
    iod="auto",
    engine="cartesian",
    num_workers=1,
    conv_frac=0.0,
):
    """Steady-state incremental fit over a batch of objects (issue #419 capstone).

    Ties the three levers into one operational maintenance pass. For each object
    in ``data`` (the current observations), routes:

    * **skip** -- the observation set is unchanged since ``prior_catalog`` (matching
      fingerprint): carry the prior fit forward verbatim, no fit.
    * **sequential update** -- observations were only appended (``prior_obs`` given
      and every prior observation is still present): update the prior with the new
      observations only, via :func:`sequential_update` (integrating just the new
      obs). Its nonlinearity gate falls back to a full refit when the update is
      too large.
    * **full refit** -- observations were removed or changed, or no per-object
      ``prior_obs`` is available: refit over all current obs, warm-started from the
      prior state when there is one, cold (IOD) when the object is new.

    Parameters
    ----------
    data : numpy structured array
        Current observations for all objects (grouped by ``primary_id_column_name``).
    cache_dir : str or None
        Kernel/ephemeris cache directory (None -> the default layup os_cache).
    prior_catalog : numpy structured array or None
        Prior fit results carrying state/cov/epoch and the ``obs_hash``/``nobs_fit``
        fingerprint columns (i.e. produced by ``orbitfit``/this driver). None -> every
        object is cold-fit.
    prior_obs : numpy structured array, optional
        The observations the prior catalog was fit from, grouped by id. Enables the
        sequential route (needs the per-object obs to diff). Without it, changed
        objects are fully refit.
    weight_data, debias : bool
        Veres (2017) weighting / MPC debiasing, as in ``orbitfit``.
    max_update_sigma : float
        Nonlinearity gate passed to :func:`sequential_update`.
    max_chi2_excess : float or None
        Old-observation chi^2 gate passed to :func:`sequential_update`.

    Returns
    -------
    (numpy structured array, dict)
        The updated result catalog (one row per object, same schema as
        ``orbitfit`` output) and a routing tally
        ``{"skip", "sequential", "sequential_fallback", "full", "cold"}``.
    """
    from collections import Counter

    pid = primary_id_column_name
    out_dtype = _get_result_dtypes(pid)
    prior_by_id = _prior_rows_by_id(np.atleast_1d(prior_catalog), pid) if prior_catalog is not None else {}
    prior_obs_by_id = _group_by_id(prior_obs, pid)

    routing = Counter()
    carried, seq_rows = [], []
    warm_ids, cold_ids = [], []

    for oid in np.unique(data[pid]):
        cur = data[data[pid] == oid]
        nobs, obs_hash = _obs_fingerprint(cur, cur.dtype.names)
        p = prior_by_id.get(oid)
        has_prior = p is not None and int(p["flag"]) == 0 and "obs_hash" in np.atleast_1d(p).dtype.names

        # Route 1: unchanged -> skip (carry the prior row forward).
        if has_prior and str(p["obs_hash"]) == obs_hash and int(p["nobs_fit"]) == nobs:
            carried.append(_carry_forward_result(p, out_dtype))
            routing["skip"] += 1
            continue

        # Route 2: append-only change with the prior obs available -> sequential update.
        if has_prior and oid in prior_obs_by_id:
            new_rows = _append_only_new_obs(cur, prior_obs_by_id[oid])
            if new_rows is not None and len(new_rows) > 0:
                seq = sequential_update(
                    p,
                    new_rows,
                    cache_dir,
                    all_data=cur,
                    weight_data=weight_data,
                    debias_data=debias,
                    max_update_sigma=max_update_sigma,
                    max_chi2_excess=max_chi2_excess,
                    primary_id_column_name=primary_id_column_name,
                    conv_frac=conv_frac,
                )
                routing["sequential" if seq.method == "sequential_update" else "sequential_fallback"] += 1
                seq_rows.append(_fitresult_to_row(seq, oid, obs_hash, nobs, out_dtype))
                continue

        # Route 3: full refit (warm if a prior exists, else cold IOD).
        (warm_ids if has_prior else cold_ids).append(oid)
        routing["full" if has_prior else "cold"] += 1

    # Full/cold refits go through orbitfit (warm objects filtered to their priors;
    # cold objects with no initial guess). Two calls keep _orbitfit's per-object
    # initial-guess lookup happy (it errors on a guess with no row for the object).
    fit_parts = []
    common = dict(
        cache_dir=cache_dir,
        primary_id_column_name=pid,
        weight_data=weight_data,
        debias=debias,
        iod=iod,
        engine=engine,
        num_workers=num_workers,
        conv_frac=conv_frac,
    )
    if warm_ids:
        sub = data[np.isin(data[pid], warm_ids)]
        fit_parts.append(orbitfit(sub, initial_guess=prior_catalog, **common))
    if cold_ids:
        sub = data[np.isin(data[pid], cold_ids)]
        fit_parts.append(orbitfit(sub, initial_guess=None, **common))

    parts = (
        ([np.concatenate(carried)] if carried else [])
        + ([np.concatenate(seq_rows)] if seq_rows else [])
        + [p for p in fit_parts if len(p)]
    )
    result = np.concatenate(parts) if parts else np.array([], dtype=out_dtype)
    return result, dict(routing)


def orbitfit_cli(
    input: str,
    input_file_format: Literal["MPC80col", "ADES_csv", "ADES_psv", "ADES_xml", "ADES_hdf5"],
    output_file: str,
    output_file_format: Literal["csv", "hdf5"] = "csv",
    chunk_size: int = 10_000,
    num_workers: int = -1,
    cli_args: Optional[Namespace] = None,
    configs=None,
):
    """This is the function that is called from the command line

    Parameters
    ----------
    input : str
        Path to the input data file.
    input_file_format : Literal[MPC80col, ADES_csv, ADES_psv, ADES_xml, ADES_hdf5]
        The format of the input data file.
    output_file_stem : str
        The stem of the output file.
    output_file_format : Literal[csv, hdf5] optional (default="csv")
        The format of the output file. Must be one of: "csv", "hdf5"
    num_workers : int, optional (default=-1)
        The number of workers to use for parallel processing of the individual
        chunk. If -1, the number of workers will be set to the number of CPUs on
        the system. The default is 1 worker.
    cli_args : argparse.Namespace, optional (default=None)
        The argparse object that was created when running from the CLI.
    """

    if cli_args is not None:
        cache_dir = cli_args.ar_data_file_path
        debias = cli_args.debias
        guess_file = Path(cli_args.g) if cli_args.g is not None else None
        weight_data = cli_args.weight_data
        output_orbit_format = cli_args.output_orbit_format
        iod = cli_args.iod
        engine = getattr(cli_args, "engine", "cartesian")
        fit_epoch = getattr(cli_args, "fit_epoch", "auto")
    else:
        cache_dir = None
        debias = False
        guess_file = None
        weight_data = False
        output_orbit_format = "COM"  # Default output orbit format.
        iod = "auto"
        engine = "cartesian"
        fit_epoch = "auto"

    _primary_id_column_name = cli_args.primary_id_column_name

    input_file = Path(input)

    output_directory = Path(output_file).parent.resolve()

    # If splitting the output has been requested, then we'll create a second output
    # file with "_flagged" appended to the stem. i.e. if the user provided "output.h5
    # then the flagged output will be "output_flagged.h5".
    if cli_args.separate_flagged:
        output_file_stem_flagged = output_file
        if output_file_format == "csv":
            output_file_flagged = Path(f"{output_file_stem_flagged}_flagged.{output_file_format.lower()}")
        else:
            output_file_stem_parts = output_file_stem_flagged.split(".")
            if len(output_file_stem_parts) > 1:
                output_file_stem_flagged = output_file_stem_parts[0] + "_flagged." + output_file_stem_parts[1]
            else:
                output_file_stem_flagged = output_file_stem_flagged + "_flagged"

            output_file_flagged = (
                Path(f"{output_file_stem_flagged}")
                if output_file_stem_flagged.endswith(".h5")
                else Path(f"{output_file_stem_flagged}.h5")
            )

    num_workers = resolve_num_workers(num_workers)

    # Check that input file exists
    if not input_file.exists():
        logger.error(f"Input file {input_file} does not exist")

    # Check that output directory exists
    if not output_directory.exists():
        logger.error(f"Output directory {output_directory} does not exist")

    # Check that chunk size is a positive integer
    if not isinstance(chunk_size, int) or chunk_size <= 0:
        logger.error("Chunk size must be a positive integer")

    # Check that the file format is valid
    if output_file_format.lower() not in ["csv", "hdf5"]:
        logger.error("File format must be 'csv' or 'hdf5'")

    reader_class, separator = INPUT_FORMAT_READERS[input_file_format]
    if reader_class is None:
        logger.error(f"File format {input_file_format} is not supported")

    reader = reader_class(
        input_file,
        primary_id_column_name=_primary_id_column_name,
        sep=separator,
        required_columns=REQUIRED_INPUT_OBSERVATIONS_COLUMN_NAMES,
    )
    if guess_file is not None:
        # Check that the guess file exists
        if not guess_file.exists():
            logger.error(f"Guess file {guess_file} does not exist")
            raise FileNotFoundError(f"Guess file {guess_file} does not exist")
        # Check that the guess file is not the same path as the input file
        if os.path.abspath(guess_file) == os.path.abspath(input_file):
            logger.error("Guess file cannot be the same as the input file")
            raise ValueError("Guess file cannot be the same as the input file")
        # Set up our initial guess file reader. Assumes a matching file format and primary id column name
        # as the input file.
        guess_reader = reader_class(
            guess_file,
            primary_id_column_name=_primary_id_column_name,
            sep=separator,
            required_columns=REQUIRED_INPUT_GUESS_COLUMN_NAMES,
        )

    chunks = create_chunks(reader, chunk_size)

    # Output is written one chunk at a time. The first write to each file
    # overwrites any stale file left by a previous run (so re-runs are
    # idempotent); later chunks append. Without this a re-run, or a re-merge onto
    # an existing file, would duplicate every row.
    _written_files = set()

    def _emit(arr, path):
        first = path not in _written_files
        _written_files.add(path)
        if output_file_format == "hdf5":
            (write_hdf5 if first else append_hdf5)(arr, path, key="data")
        else:  # csv: write_csv appends when the file already exists
            if first and os.path.exists(path):
                os.remove(path)
            write_csv(arr, path)

    for chunk in chunks:
        data = reader.read_objects(chunk)
        initial_guess = None
        if guess_file is not None:
            # Get the guesses for all the objects in the current chunk.
            initial_guess = guess_reader.read_objects(chunk)
            if len(initial_guess) != 0 and get_format(initial_guess) != "BCART_EQ":
                # If the initial guess is not in the BCART_EQ format, convert it to BCART_EQ
                initial_guess = convert(
                    initial_guess,
                    convert_to="BCART_EQ",
                    num_workers=num_workers,
                    cache_dir=cache_dir,
                    primary_id_column_name=_primary_id_column_name,
                )

        logger.info(f"Processing {len(data)} rows for {chunk}")

        fit_orbits = orbitfit(
            data,
            cache_dir=cache_dir,
            initial_guess=initial_guess,
            num_workers=num_workers,
            primary_id_column_name=_primary_id_column_name,
            debias=debias,
            weight_data=weight_data,
            iod=iod,
            engine=engine,
            configs=configs,
            fit_epoch=fit_epoch,
        )

        # Convert the fit_orbits to the preferred output format
        if output_orbit_format != "BCART_EQ":
            fit_orbits = convert(
                fit_orbits,
                convert_to=output_orbit_format,
                num_workers=num_workers,
                cache_dir=cache_dir,
                primary_id_column_name=_primary_id_column_name,
            )

        if cli_args.separate_flagged:
            fit_orbits_success, fit_orbits_failed = split_accepted_flagged(fit_orbits)

            if len(fit_orbits_success) > 0:
                _emit(fit_orbits_success, output_file)

            if len(fit_orbits_failed) > 0:
                _emit(fit_orbits_failed, output_file_flagged)

        else:  # All results go to a single output file
            _emit(fit_orbits, output_file)

    logger.info(f"Data has been written to {output_file}")


def split_accepted_flagged(fit_orbits):
    """Partition fit results into the accepted rows and the flagged ones.

    Both halves keep every column. A flagged row may still hold a fitted orbit:
    the flag values are defined in ``constants.py``, and those in
    ``CONVERGED_FLAGS`` mean the differential correction reached a solution that
    a later check then rejected. ``accepted`` and ``converged``
    (``OUTCOME_COLUMNS``) report both facts per row.
    """
    accepted_mask = fit_orbits["flag"] == FLAG_CONVERGED
    return fit_orbits[accepted_mask], fit_orbits[~accepted_mask]


def _is_valid_data(data):
    """
    Check if the input data contains all valid values.

    Parameters
    ----------
    data : numpy structured array
        The object data to validate.

    Returns
    -------
    bool
        True if the data is valid, False otherwise.
    """
    column_names = data.dtype.names
    valid_conditions = [
        len(data) >= 3,
        np.all(
            data["et"] >= -6279962400.00
        ),  # excludes all datasets before 1801, data["et"] = 0 is j2000, 6279962400.00 is seconds between 1801 and j2000
        np.all(is_numeric(data["x"])),
        np.all(is_numeric(data["y"])),
        np.all(is_numeric(data["z"])),
        np.all(is_numeric(data["vx"])),
        np.all(is_numeric(data["vy"])),
        np.all(is_numeric(data["vz"])),
    ]

    # Each row must carry a usable observable: ra/dec for optical (and streak),
    # or a delay/Doppler for radar. Validate per row so a radar file -- which has
    # no ra/dec columns -- is not rejected, while optical rows still require
    # numeric ra/dec.
    if any(c in column_names for c in ["delay", "doppler"]):
        have_radec = "ra" in column_names and "dec" in column_names
        valid_conditions.append(
            all(
                _is_radar(d, column_names) or (have_radec and is_numeric(d["ra"]) and is_numeric(d["dec"]))
                for d in data
            )
        )
    else:
        valid_conditions.append(np.all(is_numeric(data["ra"])))
        valid_conditions.append(np.all(is_numeric(data["dec"])))

    return all(valid_conditions)


def is_numeric(obj):  # checks object is numeric by checking object has all required attributes
    attrs = ["__add__", "__sub__", "__mul__", "__truediv__", "__pow__"]
    return all(hasattr(obj, attr) for attr in attrs)
