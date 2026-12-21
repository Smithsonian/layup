import gzip
import json
import logging
import multiprocessing
import os
import sys
import signal
import tempfile
from importlib.resources import files

import numpy as np
import pooch
import requests
import spiceypy as spice
from sorcha.ephemeris.simulation_geometry import barycentricObservatoryRates
from sorcha.ephemeris.simulation_parsing import Observatory as SorchaObservatory
from sorcha.ephemeris.simulation_setup import furnish_spiceypy

from layup.constants import AU_KM
from layup.routines import FitResult
from layup.utilities.layup_configs import LayupConfigs
from layup.utilities.special_observatories import (
    SPACE_OBSERVATORIES,
    et_to_jd_tdb,
    query_horizons_geocentric,
)
from layup.utilities.cache_location import default_cache_dir

""" A module for utilities useful for processing data in structured numpy arrays """

# A moving/space-based observer's geocentric position is cached per (obscode,
# epoch) and that cache is shared across every object processed by one
# LayupObservatory. Space telescopes (TESS = C57, WISE = C51) image many asteroids
# in a single exposure, so different objects each carry a record for the same
# (observatory, epoch); the satellite's one true position at that instant is
# reported per record at finite (~km) precision, so those records differ slightly.
# Accept differences up to this many km -- they are the same body at the same
# instant, astrometrically indistinguishable at the km level, so the most recent is
# used. A larger difference exceeds any plausible reporting spread and likely
# signals a units/frame error, so it is logged (never fatal -- a corrupt observer
# position shows up as a diverging fit). Surfaced by the MPC full-catalog fit:
# C57 = TESS (~1.4 km, near lunar distance) and C51 = WISE (~4 km, low Earth orbit).
_OBSERVER_POSITION_WARN_KM = 100.0

# Start worker processes with "spawn" rather than the platform default.
#
# On Linux the default start method is "fork", which clones the whole parent
# process -- including any mutexes other threads hold at the instant of the
# fork, in their *locked* state.  layup imports JAX (via layup.convert ->
# orbit_conversion) at module load, and JAX/XLA runs background threads, so a
# forked worker can inherit a permanently-locked JAX mutex and deadlock the
# first time it touches it.  This is the cause of the ubuntu CI hangs in
# orbit-fit/convert workflows with num_workers > 1 (see issues #256 and #302).
#
# "spawn" launches a fresh interpreter per worker, inheriting none of the
# parent's locks or threads, so the deadlock cannot occur.  macOS already
# defaults to "spawn" (which is why the hang was Linux-only); pinning it here
# makes every platform behave the same.  ("forkserver" would also work and is
# cheaper, but "spawn" is the most portable and matches the macOS default.)
_MP_CONTEXT = multiprocessing.get_context("spawn")

# Environment override for the automatic worker count, mirroring OMP_NUM_THREADS
# and friends: a caller that already knows how much of the machine it owns can
# say so without threading the value through every layup call.
_NUM_WORKERS_ENV = "LAYUP_NUM_WORKERS"

logger = logging.getLogger(__name__)

# WGS84 reference ellipsoid, used to place a roving observer (MPC code 247),
# whose position is reported as geodetic longitude/latitude and height rather
# than as a geocentric vector (issue #282). The semi-major axis is deliberately
# the same number sorcha's RADIUS_EARTH_KM carries, because
# barycentricObservatoryRates scales by that constant: expressing the result in
# units of WGS84_A_KM is what makes the two consistent.
WGS84_A_KM = 6378.137
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def geodetic_to_earth_fixed(longitude_deg, latitude_deg, height_m):
    """Convert a WGS84 geodetic position to a dimensionless Earth-fixed vector.

    The result is in the same representation as the MPC parallax constants of a
    fixed station -- ``(rho cos(phi') cos(lon), rho cos(phi') sin(lon),
    rho sin(phi'))``, in units of the Earth's equatorial radius, in the ITRF
    frame -- so a roving observer can take the ordinary ground-station path
    through ``barycentricObservatoryRates``.

    That routing is the point, and it is not merely convenient. A roving
    observer stands on the rotating Earth, so its velocity is dominated by
    Earth rotation (up to ~0.46 km/s at the equator). The moving-observatory
    path adds a geocentric vector to Earth's barycentric state and falls back to
    Earth's velocity alone, which would silently drop that term; the
    ground-station path derives both position and velocity from the ITRF-to-J2000
    rotation and gets it right.

    Parameters
    ----------
    longitude_deg : float or array
        East longitude on WGS84, in degrees.
    latitude_deg : float or array
        Geodetic (not geocentric) latitude on WGS84, in degrees.
    height_m : float or array
        Height above the WGS84 ellipsoid, in metres.

    Returns
    -------
    tuple
        The (x, y, z) Earth-fixed position in units of the Earth's equatorial
        radius.
    """
    lon = np.radians(np.asarray(longitude_deg, dtype=float))
    lat = np.radians(np.asarray(latitude_deg, dtype=float))
    height_km = np.asarray(height_m, dtype=float) / 1000.0

    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    # Radius of curvature in the prime vertical.
    prime_vertical = WGS84_A_KM / np.sqrt(1.0 - WGS84_E2 * sin_lat**2)

    rho_cos_phi = (prime_vertical + height_km) * cos_lat / WGS84_A_KM
    rho_sin_phi = (prime_vertical * (1.0 - WGS84_E2) + height_km) * sin_lat / WGS84_A_KM
    return rho_cos_phi * np.cos(lon), rho_cos_phi * np.sin(lon), rho_sin_phi


# default Cache directory name where the layup auxiliary files are stored when layup bootstrap is ran
# eg on Mac ~/Library/Caches/layup
CACHE_DIR_NAME = "layup"


def _running_inside_a_worker():
    """Whether this process is already one of several running in parallel.

    Two ways that happens:

    * ``multiprocessing.parent_process()`` is set -- we are a child of a process
      pool, either layup's own (a fit that calls ``convert``, say) or the
      caller's.
    * ``PYTEST_XDIST_WORKER`` is set -- pytest-xdist has given this process one
      slice of the machine. xdist workers are started by execnet, not by
      multiprocessing, so the first check does not see them.

    Both mean the same thing operationally: this process does not own the whole
    machine and must not size a pool as though it did.
    """
    if multiprocessing.parent_process() is not None:
        return True
    return bool(os.environ.get("PYTEST_XDIST_WORKER"))


def resolve_num_workers(num_workers):
    """Resolve a requested worker count to the number of processes to start.

    ``num_workers >= 0`` is honoured as given -- an explicit request always wins.
    A negative value means "decide for me", and that decision is the point of
    this function: **the automatic answer must account for parallelism we are
    already inside of.**

    ``os.cpu_count()`` reports the size of the machine, not the share of it this
    process owns. When several layup processes run at once -- N pytest-xdist
    workers, a SLURM array task per core, a caller's own pool -- each one sizing
    its pool at ``os.cpu_count()`` oversubscribes the machine by a factor of N.
    On a small runner that is enough to wedge it: N x N spawned interpreters,
    each re-importing layup and JAX, thrashing a handful of cores. The same
    mistake one level down (N workers x N OpenBLAS threads) is what
    ``tests/layup/conftest.py`` pins the threadpool variables to avoid.

    So, for a negative request, in order:

    1. ``LAYUP_NUM_WORKERS`` if set -- an explicit statement of our share.
    2. 1, if we are already inside a worker process (see
       :func:`_running_inside_a_worker`).
    3. The number of CPUs actually available to us. On Linux that is the
       affinity mask, which respects cgroup/taskset limits; ``os.cpu_count()``
       does not.

    Parameters
    ----------
    num_workers : int
        Requested worker count. Negative means automatic.

    Returns
    -------
    int
        Worker count to use, always >= 1 for the automatic path.
    """
    if num_workers is not None and num_workers >= 0:
        return num_workers

    override = os.environ.get(_NUM_WORKERS_ENV)
    if override:
        try:
            return max(1, int(override))
        except ValueError:
            raise ValueError(f"{_NUM_WORKERS_ENV} must be an integer; got {override!r}.") from None

    if _running_inside_a_worker():
        return 1

    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:  # not Linux
        return max(1, os.cpu_count() or 1)


def write_fallback_obscodes():
    """Decompress the observatory-codes file bundled with layup to a plain JSON
    file and return its path.

    The MPC observatory-codes file is normally downloaded from
    minorplanetcenter.net on first use.  When that download fails (e.g. the MPC
    server is unreachable, as has happened on CI runners), we fall back to the
    copy shipped in ``layup/data/ObsCodes.json.gz`` instead of failing the run.
    Observatory codes change rarely, so a slightly stale fallback is far better
    than a hard failure.  Returns a path suitable for ``Observatory``'s
    ``oc_file`` argument (which reads the decompressed JSON directly).
    """
    compressed = files("layup.data").joinpath("ObsCodes.json.gz").read_bytes()
    dest = os.path.join(tempfile.gettempdir(), "layup_obscodes_fallback.json")
    with open(dest, "wb") as f:
        f.write(gzip.decompress(compressed))
    return dest


def _init_worker():
    """
    This removes signal error for the subprocesses that are parallised.
    Therefore the main process is the only thing in control of a keyboard error
    and terminates the subprocesses.

    Copyright (c) Amethyst Reese
    Licensed under the MIT License
    Adapted from Amethyst Reese's blog, [https://noswap.com/blog/python-multiprocessing-keyboardinterrupt]
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _pool_is_up(_=None):
    """A no-op task, used only to wait for a worker to finish starting."""
    return True


def _apply_func_with_kwargs(func, data, kwargs):
    """
    Utility function that unpacks the tuple to run the function and
    kwargs.
    """
    return func(data, **kwargs)


def _run_pool(tuple_task_list, n_workers, per_task_budget_s=None, task_labels=None):
    """
    General function to run multi_processing.Pool.
    This function spawns (_MP_CONTEXT) a pool of n_workers and
    uses pool.starmap to iterate through the list of tuples in tuple_task_list for function
    _apply_with_kwargs. Code then returns the concatenated results from the workers.

    Copyright (c) Amethyst Reese
    Licensed under the MIT License
    Adapted parts from Amethyst Reese's blog, [https://noswap.com/blog/python-multiprocessing-keyboardinterrupt]


    Parameters
    -----------

    tuple_task_list : list of (func, chunked_data, kwargs) tuples
        list of tuples containing arguments used for the _apply_with_kwargs function.
    n_workers : int
        Number of workers/cores used.
    per_task_budget_s : float, optional
        Wall-clock budget per task, in seconds. ``None`` (the default) keeps the
        original behaviour exactly: ``starmap``, which returns only once every
        task has finished.

        When set, the pool is given an overall deadline of
        ``per_task_budget_s * ceil(n_tasks / n_workers)`` -- the time the whole
        batch should take if every task used its full budget. Tasks still
        running at the deadline are abandoned, the pool is terminated, and the
        results of everything that finished are returned (issue #492).

        The budget is enforced against the batch rather than against each task
        because a worker cannot report when its task *started*: the parent sees
        only submission and completion. A per-task deadline would need a fresh
        pool per wave of ``n_workers`` tasks, which is exact but respawns a
        worker (~80 ms) every wave.
    task_labels : sequence, optional
        One label per task, used only to name the abandoned ones in the warning.
        Without it they are reported by index.

    Returns
    --------
    results : np.array
        The concatenated results of all the cores/workers. With a budget set,
        this omits any abandoned task -- which is the point: one object that
        never converges used to hold every other result in the run.
    """
    with _MP_CONTEXT.Pool(processes=n_workers, initializer=_init_worker) as pool:  # parallel across n_workers
        try:
            if per_task_budget_s is None:
                # starmaps takes a function and an iterable parameter (in this casue the list)
                # and iterates through all the chunked data. (each chunk is given a core)
                results = pool.starmap(_apply_func_with_kwargs, tuple_task_list, chunksize=1)
            else:
                results = _collect_within_budget(
                    pool, tuple_task_list, n_workers, per_task_budget_s, task_labels
                )
        except KeyboardInterrupt:
            # if keyboard interupt stop all processes
            pool.terminate()
            pool.join()
            logger.error("Processing canceled due to keyboard exit.")
            raise
        else:
            pool.close()
            pool.join()
    if not results:
        return np.empty(0)
    return np.concatenate(results)


def _collect_within_budget(pool, tuple_task_list, n_workers, per_task_budget_s, task_labels=None):
    """Submit every task, and return the results of those that finish in time.

    ``starmap`` returns only once the slowest task has finished, so a single
    object that never converges withholds every other result in the run --
    fitting 108 short arcs took over an hour with no output, where the same 108
    fitted one at a time took under a minute, because two of them ground
    indefinitely (issue #492).

    Nothing here interrupts a running task. A fit that has entered the C
    integrator cannot be preempted from Python -- a signal handler runs only at
    a bytecode boundary -- so the budget is enforced by abandoning the task and
    terminating the pool, not by unwinding the call. The worker is killed with
    it.
    """
    import math
    import time

    # Wait for every worker to finish starting BEFORE the clock starts. Worker
    # startup is not task time, and it is not small or predictable: spawning a
    # process and importing Layup into it took 80 ms on a warm developer
    # machine and longer than a 2 s budget on a cold CI runner, where it
    # consumed the whole budget and every task was abandoned before it began.
    for warm in [pool.apply_async(_pool_is_up) for _ in range(n_workers)]:
        warm.get()

    pending = {}
    for i, task in enumerate(tuple_task_list):
        pending[pool.apply_async(_apply_func_with_kwargs, task)] = i

    waves = math.ceil(len(tuple_task_list) / max(n_workers, 1))
    deadline = time.monotonic() + per_task_budget_s * waves

    results = []
    while pending:
        for async_result in [a for a in pending if a.ready()]:
            results.append(async_result.get())
            del pending[async_result]
        if not pending:
            break
        if time.monotonic() >= deadline:
            abandoned = sorted(pending.values())
            names = [str(task_labels[i]) if task_labels is not None else f"#{i}" for i in abandoned]
            logger.warning(
                "Abandoned %d of %d objects after the %.0f s budget "
                "(%.0f s per object x %d waves of %d workers): %s. "
                "Results for the other %d are returned.",
                len(abandoned),
                len(tuple_task_list),
                per_task_budget_s * waves,
                per_task_budget_s,
                waves,
                n_workers,
                ", ".join(names[:10]) + (" ..." if len(names) > 10 else ""),
                len(results),
            )
            pool.terminate()
            break
        time.sleep(0.05)
    return results


def process_data(data, n_workers, func, **kwargs):
    """
    Process a structured numpy array in parallel for a given function and keyword arguments

    Parameters
    ----------
    data : numpy structured array
        The data to process.
    n_workers : int
        The number of workers to use for parallel processing.
    func : function
        The function to apply to each block of data within parallel.
    **kwargs : dictionary
        Extra arguments to pass to the function.

    Returns
    -------
    res : numpy structured array
        The processed data concatenated from each function result
    """
    if n_workers < 1:
        raise ValueError(f"n_workers must be greater than 0, {n_workers} was provided.")

    if len(data) == 0:
        return data

    # Divide our data into blocks to be processed by each worker
    block_size = max(1, int(np.ceil(len(data) / n_workers)))
    # Create a list of tuples of the form (start, end) where start is the starting index of the block
    # and end is the last index of the block + 1.
    blocks = [(i, min(i + block_size, len(data))) for i in range(0, len(data), block_size)]

    # creates a tuple of the function, chunked data and addionall args to be iterated over in the pool
    tuple_task_list = [(func, data[start:end], kwargs) for start, end in blocks]

    return _run_pool(tuple_task_list, n_workers)


def process_data_by_id(data, n_workers, func, primary_id_column_name, per_object_budget_s=None, **kwargs):
    """
    Process a structured numpy array in parallel for a given function and
    keyword arguments. Instead of distributing the data across all available workers
    it is expected that the data will contain a primary id column. The data will be
    split by the unique values in the primary id column and each block of data will
    be processed in parallel.

    Parameters
    ----------
    data : numpy structured array
        The data to process. Expected to contain a primary id column.
    n_workers : int
        The number of workers to use for parallel processing.
    func : function
        The function to apply to each block of data within parallel.
    **kwargs : dictionary
        Extra arguments to pass to the function.

    Returns
    -------
    res : numpy structured array
        The processed data concatenated from each function result. With a budget
        set, objects abandoned at the deadline are omitted and named in a
        warning, rather than every result being withheld by the slowest (#492).
    """
    if n_workers < 1:
        raise ValueError(f"n_workers must be greater than 0, {n_workers} was provided.")

    #! Perhaps this should be None, or raise and exception that is caught by the
    #! caller. If we return `data`, the columns won't match the columns of the
    #! processed data.
    if len(data) == 0:
        return data

    kwargs["primary_id_column_name"] = primary_id_column_name
    # list of pids
    ids = np.unique(data[primary_id_column_name])
    pid_list = [data[data[primary_id_column_name] == id] for id in ids]
    # tuple list of function, data (pid chunked) and args used
    tuple_task_list = [(func, pid_chunked_data, kwargs) for pid_chunked_data in pid_list]

    # Each task is ONE object here, so a per-task budget is a per-object budget.
    return _run_pool(tuple_task_list, n_workers, per_task_budget_s=per_object_budget_s, task_labels=ids)


# g(r) law of a non-gravitational fit, [alpha, nm, nn, nk, r0] (Marsden et al.
# 1973), saved with the amplitudes it refers to.
GOFR_COLUMNS = ["gr_alpha", "gr_nm", "gr_nn", "gr_nk", "gr_r0"]
GOFR_DEFAULT = (1.0, 2.0, 1.0, 0.0, 1.0)  # asteroidal inverse square (r / 1 au)^-2
_NONGRAV_PARAMS = ("a1", "a2", "a3")


def get_nongrav_cov_columns(nongrav_names):
    """Columns that complete the joint covariance of a non-gravitational fit.

    For each fitted amplitude ``n`` (``"A1"``..``"A3"``): ``cov_0_n`` ..
    ``cov_5_n``, its covariance with the six state elements; then ``cov_n_m``
    for each pair of fitted amplitudes; then the g(r) columns. The amplitude
    variances are the squares of the existing ``a{n}_unc`` columns.

    The state-amplitude columns always refer to the equatorial barycentric
    Cartesian state (BCART_EQ) at the row's epoch, whatever the row's FORMAT:
    ``convert`` changes the 6x6 block but carries these unchanged, and
    ``predict``/``propagate`` work in BCART_EQ.
    """
    names = [str(n).lower() for n in nongrav_names]
    if not names:
        return []
    cols = [f"cov_{i}_{n}" for n in names for i in range(6)]
    cols += [f"cov_{a}_{b}" for k, a in enumerate(names) for b in names[k + 1 :]]
    return cols + list(GOFR_COLUMNS)


def get_present_nongrav_columns(column_names):
    """All non-gravitational columns present in ``column_names``, in a fixed order:
    values and uncertainties, then the joint-covariance and g(r) columns."""
    present = set(column_names)
    fitted = [n for n in _NONGRAV_PARAMS if n in present]
    cols = [c for n in fitted for c in (n, n + "_unc", n + "_arc2", n + "_arc2_unc")]
    cols += get_nongrav_cov_columns(fitted)
    return [c for c in cols if c in present]


def get_cov_columns():
    """
    Get the covariance columns that are expected in the structured numpy array
    representing our orbit fit output result.

    Columns are a flattened version of the covariance matrix, which is a 6x6 matrix
    where the first first row and first 6 items are:

    [cov_00, cov_01, cov_02, cov_03, cov_04, cov_05]

    and the last row and last 6 items of the flattened matrix are:
    [cov_50, cov_51, cov_52, cov_53, cov_54, cov_55]

    Returns
    -------
    cov_columns : list[str]
        The covariance columns in the data.
    """
    # Get the covariance columns from the data
    return [f"cov_{i}_{j}" for i in range(6) for j in range(6)]


def has_cov_columns(data):
    """
    Check if the data has the expected covariance columns.

    Parameters
    ----------
    data : numpy structured array
        The data to check.

    Returns
    -------
    bool
        True if the data has covariance columns, False otherwise.
    """
    # Check if the data has the expected covariance columns
    return all(col in data.dtype.names for col in get_cov_columns())


def parse_cov(orbit_row, flatten=False):
    """
    Parse the covariance matrix from a structured numpy array representing our
    orbit fit output result.

    Parameters
    ----------
    orbit_row : numpy structured array
        The row of the structured array representing an orbit.
    flatten: bool, optional
        If True, return a flattened covariance matrix. If False, return a 6x6 covariance matrix.
        Default is False.
    Returns
    -------
    cov : numpy array
        The parsed covariance matrix.
    """
    if not has_cov_columns(orbit_row):
        raise ValueError("The row does not have the expected covariance columns.")
    # Construct the flattened covariance matrix from the columns of the fit result
    res = np.array([orbit_row[col] for col in get_cov_columns()])
    return res if flatten else res.reshape((6, 6))


def parse_fit_result(
    fit_result_row,
    orbit_colm_flag=True,
    orbit_para=None,
):
    """
    Parse the initial guess data from a structured numpy array representing our
    orbit fit output result.

    Parameters
    ----------
    fit_result_row : numpy structured array
        The row of the structured array representing the orbit fit result.
    Returns
    -------
    res : FitResult
        The parsed fit result.
    """
    if orbit_para is None:
        orbit_para = ["x", "y", "z", "xdot", "ydot", "zdot"]

    if isinstance(fit_result_row, np.ndarray) and fit_result_row.shape == (1,):
        fit_result_row = fit_result_row[0]

    res = FitResult()

    if orbit_colm_flag:
        res.csq = fit_result_row["csq"]  # The chi-squared value of the fit
        res.ndof = fit_result_row["ndof"]  # The number of degrees of freedom
        # The number of iterations used during the fitting process.
        res.niter = fit_result_row["niter"]

    # The state vector of the fit result
    res.state = [fit_result_row[param] for param in orbit_para]
    # While orbitfit saves the epoch in MJD_TDB, internal calculations use JD_TDB
    res.epoch = fit_result_row["epochMJD_TDB"] + 2400000.5
    # Construct the flattened covariance matrix from the columns of the fit result
    cov = np.zeros(36)
    for i, col in enumerate(get_cov_columns()):
        try:
            # If there is no value in the input file that this row came from,
            # the fit_result_row[col] will be np.nan.
            if not np.isnan(fit_result_row[col]):
                cov[i] = fit_result_row[col]
            else:
                cov[i] = 0.0
        except ValueError:
            # If the `col` column isn't present in fit_result_row, we assign 0.0
            cov[i] = 0.0
    res.cov = cov

    # Carry the fitted non-gravitational parameters back onto the FitResult
    # (issue #522). The a1/a2/a3 columns exist only when a non-gravitational fit
    # ran, so their presence is what identifies which were active. Without this
    # the parameters are silently dropped at the Python boundary and every
    # downstream propagation -- predict, residuals_at_state, sequential_update --
    # runs gravity-only on a state that was fitted with non-gravs.
    names = getattr(fit_result_row, "dtype", None)
    names = set(names.names) if names is not None and names.names else set()
    mask = 0
    for bit, col in ((1, "a1"), (2, "a2"), (4, "a3")):
        if col in names:
            val = float(fit_result_row[col])
            if np.isfinite(val) and val != 0.0:
                setattr(res, col, val)
                mask |= bit
    res.nongrav_mask = mask

    # Joint covariance of the fitted amplitudes: the state-amplitude
    # and amplitude-amplitude blocks, and the g(r) law. The amplitude variances
    # come from a{n}_unc, but are used only when the cross terms are present too:
    # a row written before they were saved predicts with the 6x6 state block
    # alone, as it always has, rather than with half of the joint covariance.
    fitted = [k for k, n in enumerate(_NONGRAV_PARAMS) if mask & (1 << k)]
    cross_cols = [f"cov_{i}_{_NONGRAV_PARAMS[k]}" for k in fitted for i in range(6)]
    if fitted and all(c in names and np.isfinite(float(fit_result_row[c])) for c in cross_cols):
        cross = np.zeros(18)
        acov = np.zeros(9)
        for k in fitted:
            n = _NONGRAV_PARAMS[k]
            for i in range(6):
                cross[i * 3 + k] = float(fit_result_row[f"cov_{i}_{n}"])
            unc = float(fit_result_row[n + "_unc"]) if n + "_unc" in names else np.nan
            acov[k * 3 + k] = unc * unc if np.isfinite(unc) else 0.0
            for l in fitted:
                if l > k:
                    c = f"cov_{n}_{_NONGRAV_PARAMS[l]}"
                    v = float(fit_result_row[c]) if c in names else 0.0
                    acov[k * 3 + l] = acov[l * 3 + k] = v if np.isfinite(v) else 0.0
        res.ng_cross = list(cross)
        res.ng_cov = list(acov)
    if fitted and all(c in names for c in GOFR_COLUMNS):
        gofr = [float(fit_result_row[c]) for c in GOFR_COLUMNS]
        if all(np.isfinite(gofr)):
            res.gofr = gofr

    return res


def create_chunks(reader, chunk_size):
    """For a given reader create a list of lists of object ids such that the total
    number of entries in the file for all object ids in a given list, will be
    less than the chunk size.

    Parameters
    ----------
    reader : ObjectDataReader
        The file reader object for the input file
    chunk_size : int
        The maximum number of rows to be included in a single list of ids

    Returns
    -------
    chunks : list[list[ObjIds]]
        A list of lists of object ids that can be passed to the reader's read_objects
        method.
    """
    # Force the reader to build the id table and id count dictionary
    reader._build_id_map()

    # Find all object ids with more rows than the max allowed number of rows.
    exceeds_id_list = []
    for k, v in reader.obj_id_counts.items():
        if v > chunk_size:
            exceeds_id_list.append(k)

    # Log an error if the any of the objects have more rows than the chunk size
    if exceeds_id_list:
        logger.error("The following objects have more rows than the max allowed number of rows.")
        for k in exceeds_id_list:
            logger.error(f"Object id {k} has {reader.obj_id_counts[k]} rows")
        raise ValueError("At least one object has more rows than the max allowed number of rows.")

    chunks = []
    obj_ids_in_chunk = []
    accumulator = 0

    # Loop over the object id counts dictionary
    for k, v in reader.obj_id_counts.items():
        # Check if the chunk size is exceeded, if so, save the current chunk and start a new chunk
        if accumulator + v > chunk_size:
            chunks.append(obj_ids_in_chunk)
            obj_ids_in_chunk = []
            accumulator = 0

        # Increase the accumulator and add the object id to the current chunk
        accumulator += v
        obj_ids_in_chunk.append(k)

    # Add the last chunk if it is not empty
    if obj_ids_in_chunk:
        chunks.append(obj_ids_in_chunk)

    return chunks


# Simple wrapper class to mimic the arguments expected by Sorcha methods.
class FakeSorchaArgs:
    def __init__(self, cache_dir=None):
        # Sorcha allows this argument to be None, so simply use that here
        self.ar_data_file_path = cache_dir


def layup_furnish_spiceypy(cache_dir, config=None):
    """A simple wrapper to furnish spiceypy kernels."""
    # A simple class to mimic the arguments processed by Sorcha's observatory class
    if config == None:
        config = LayupConfigs()
    furnish_spiceypy(FakeSorchaArgs(cache_dir), config.auxiliary)


class LayupObservatory(SorchaObservatory):
    """
    A wrapper around Sorcha's Observatory class to provide additional functionality for Layup.
    """

    def __init__(self, cache_dir=None, configs=None):
        """Create an instance of the LayupObservatory class.

        Parameters
        ----------
        cache_dir : str, optional
            The location of the cache directory containing the bootstrapped files.
            If the files or cache is not present, the files will be downloaded, by default None
        """

        if cache_dir is None:
            cache_dir = str(pooch.os_cache(CACHE_DIR_NAME))

        # Get Layup configs
        if configs == None:
            configs = LayupConfigs()

        # Kept so space-observatory Horizons lookups land their persistent
        # (naif_id, jd) -> state cache under the same cache directory.
        self.cache_dir = cache_dir

        # Furnish the spiceypy kernels
        layup_furnish_spiceypy(cache_dir, configs)

        # Decide the observatory-codes source *before* handing off to Sorcha's
        # Observatory. Sorcha downloads the codes from the MPC when the
        # uncompressed file is not already cached -- and that download is a
        # 25-retry pooch fetch (see make_retriever) with no short timeout, so a
        # slow/flaky MPC can wedge it for over an hour. When that happens at
        # pytest collection/fixture time it even escapes pytest-timeout, hanging
        # CI runs (issue #388). We therefore only allow the network copy when it
        # is *already cached* (put there by `layup bootstrap`); otherwise we hand
        # Sorcha the copy bundled with layup immediately -- no blocking download
        # on the fit path. `layup bootstrap` remains the way to refresh the codes.
        oc_file = (
            None if self._cached_obscodes_present(cache_dir, configs.auxiliary) else write_fallback_obscodes()
        )
        if oc_file is not None:
            logger.info(
                "Observatory codes not found in the cache; using the copy bundled "
                "with layup. Run `layup bootstrap` to fetch the latest from the MPC."
            )

        try:
            super().__init__(FakeSorchaArgs(cache_dir), configs.auxiliary, oc_file=oc_file)
        except (requests.exceptions.RequestException, json.JSONDecodeError) as exc:
            # Defensive fallback: the cached codes file was unreadable/corrupt (or
            # a download slipped through and failed). Use the bundled copy rather
            # than failing the run.
            logger.warning(
                "Could not load observatory codes (%s); " "falling back to the copy bundled with layup.",
                exc,
            )
            super().__init__(
                FakeSorchaArgs(cache_dir),
                configs.auxiliary,
                oc_file=write_fallback_obscodes(),
            )

        # A cache of barycentric positions for observatories of the form {obscode: {et: (x, y, z)}}
        self.cached_obs = {}

        # Optional user-supplied geocentric observer velocities (km/s, ICRF),
        # keyed by the same per-epoch cache key as ObservatoryXYZ (issue #147).
        # Empty unless ADES vel1/vel2/vel3 columns are provided for a moving
        # observer; _barycentric_moving_observatory falls back to Earth's
        # velocity for keys that are absent here.
        self.ObservatoryVel = {}

        # Per-epoch cache keys whose ObservatoryXYZ entry is a dimensionless
        # Earth-fixed vector rather than a geocentric vector in km -- currently
        # a roving observer whose position arrived as WGS84 geodetic (issue
        # #282). These take the fixed-station transform despite having a
        # per-epoch key, so the dispatch cannot be made on the key alone.
        self.ObservatoryEarthFixed = set()

    @staticmethod
    def _cached_obscodes_present(cache_dir, auxconfigs):
        """Whether the decompressed observatory-codes file is already cached.

        Mirrors the check inside Sorcha's ``Observatory`` -- which downloads the
        codes from the MPC only when this uncompressed file is absent -- so we can
        make the same decision *before* the download would happen and avoid it
        (see :meth:`__init__`). ``cache_dir`` defaults to pooch's per-user cache,
        exactly as the retriever does.
        """
        cache_path = cache_dir if cache_dir else default_cache_dir()
        return os.path.isfile(os.path.join(str(cache_path), auxconfigs.observatory_codes))

    def convert_to_geocentric(self, obs_location: dict) -> tuple:
        """Convert an observatory's parallax constants to geocentric coordinates.

        This overrides Sorcha's ``Observatory.convert_to_geocentric``, which gates
        on the truthiness of the parallax constants
        (``obs_location.get("sin", False)``). A constant that is legitimately
        ``0.0`` -- e.g. the geocenter (codes 500/244/248: Longitude=cos=sin=0),
        Greenwich (code 000: Longitude=0), or an equatorial station such as Quito
        (code 782: sin=0) -- is falsy, so the base class wrongly reports the
        observatory as having no fixed position. Layup then routes it to the
        moving-observatory path and raises "invalid coordinates" for plain MPC
        input that carries no per-observation position (issue #286).

        We instead test for the *presence* of the constants. Codes that have no
        position keys at all (roving observer 247, space telescopes WISE/TESS/HST,
        ...) still return ``(None, None, None)`` and are correctly routed to the
        ADES per-observation position path. The geocenter resolves to a (0, 0, 0)
        offset from Earth's center, which is exactly right.

        Parameters
        ----------
        obs_location : dict
            Dictionary with Longitude and the sin/cos of the observatory latitude.

        Returns
        -------
        tuple
            Geocentric position (x, y, z), or (None, None, None) when the
            observatory has no fixed position.
        """
        longitude = obs_location.get("Longitude")
        cos = obs_location.get("cos")
        sin = obs_location.get("sin")
        if longitude is not None and cos is not None and sin is not None:
            longitude_rad = longitude * np.pi / 180.0
            return (cos * np.cos(longitude_rad), cos * np.sin(longitude_rad), sin)
        return (None, None, None)

    def create_obscode_cache_key(self, obscode, et):
        """
        Create a cache key for the observatory coordinates.

        Parameters
        ----------
        obscode : str
            The observatory code.
        et : float
            The ephemeris time.

        Returns
        -------
        str
            The cache key for the observatory coordinates.
        """
        return f"{obscode}_{et}"

    def populate_observatory(self, obscode, et, data):
        """
        Populate the observatory coordinates for a given observatory code and ephemeris time and
        provide the key that can be used to access the coordinates for the observatory in the cache
        at the given epoch. This is used to generalize the case where the observatory
        does not have a fixed position and the coordinates are provided in the data.

        Parameters
        ----------
        obscode : str
            The observatory code.
        et : float
            The ephemeris time.
        data : numpy structured array
            A row of the structured array of the orbit data to process.

        Returns
        -------
        obscode_cache_key : str
            The cache key for the observatory coordinates at the given epoch.
        """
        obscode_cache_key = obscode
        coords = self.ObservatoryXYZ.get(obscode, None)
        # Update the cached coordinates and obscode_cache_key for the case of a moving observatory
        if coords is None or None in coords or np.isnan(coords).any():
            obscode_cache_key = self.create_obscode_cache_key(obscode, et)

            # A space-based ("special case") observatory -- a spacecraft such as
            # HST or JWST (issue #55) -- has no parallax constants. When the user
            # does not supply an explicit per-observation position for it, resolve
            # its geocentric state from JPL Horizons. A user-supplied ADES
            # position always takes priority (handled by the block below).
            if obscode in SPACE_OBSERVATORIES and not self._has_ades_position(data):
                self._populate_space_observatory(obscode, et, obscode_cache_key)
                return obscode_cache_key

            # The observatory does not have a fixed position, so don't try to calculate barycentric coordinates.
            # A non-fixed observatory must carry its reference frame ('sys'), center ('ctr') and the three
            # position components ('pos1'/'pos2'/'pos3') in the data.
            for field in ("sys", "ctr", "pos1", "pos2", "pos3"):
                if field not in data.dtype.names:
                    raise ValueError(
                        f"The data must have a '{field}' field for non-fixed position observatory {obscode}."
                    )
            coords = np.array([data["pos1"], data["pos2"], data["pos3"]])
            # NaN here means this obscode has no parallax constants in the local
            # ObsCodes.json AND the observation carried no position. That is almost
            # always a *ground* station added to the MPC list after the cached
            # ObsCodes.json -- not a genuinely non-fixed observatory (those carry a
            # real pos1/pos2/pos3). Give an actionable message pointing at the stale
            # codes file rather than the misleading "invalid coordinates" (issue #404).
            if coords is None or np.isnan(coords).any():
                raise ValueError(
                    f"Observatory code '{obscode}' is not in the local observatory-codes "
                    f"file (ObsCodes.json) and no position was supplied with the observation. "
                    f"If it is a ground station, refresh the codes with `layup bootstrap` -- "
                    f"the cached list may predate it; otherwise the code may be invalid. "
                    f"(epoch et={et})"
                )

            # Check if the coordinates are in a reference frame that we support.
            if data["sys"] not in ["ICRF_KM", "ICRF_AU", "WGS84"]:
                raise ValueError(
                    f"Observatory {obscode} has an unsupported reference frame {data['sys']} at epoch {et}. Please use ICRF_KM, ICRF_AU or WGS84."
                )
            if data["ctr"] != 399:
                raise ValueError(
                    f"Observatory {obscode} has an unsupported center {data['ctr']}. Please use the 399 (Earth)."
                )

            earth_fixed = data["sys"] == "WGS84"
            if earth_fixed:
                # A roving observer (code 247) reports geodetic longitude,
                # latitude and height rather than a geocentric vector. Convert it
                # to the dimensionless Earth-fixed form a fixed station uses, so
                # it takes the ground-station path and picks up Earth rotation
                # in both position and velocity (issue #282).
                coords = np.array(geodetic_to_earth_fixed(coords[0], coords[1], coords[2]))
                self.ObservatoryEarthFixed.add(obscode_cache_key)
            elif data["sys"] == "ICRF_AU":
                # Convert the coordinates to km if they are in AU
                coords *= AU_KM

            # A repeat position for the same (obscode, epoch) -- e.g. two objects
            # co-observed by a space telescope in one exposure -- normally differs
            # only at reporting precision; warn only on a gross difference (a likely
            # units/frame error) and never crash. See _OBSERVER_POSITION_WARN_KM.
            if obscode_cache_key in self.ObservatoryXYZ:
                scale = WGS84_A_KM if earth_fixed else 1.0
                diff_km = scale * float(np.linalg.norm(self.ObservatoryXYZ[obscode_cache_key] - coords))
                if diff_km > _OBSERVER_POSITION_WARN_KM:
                    logger.warning(
                        f"Observatory {obscode} reported positions differing by {diff_km:.1f} km at the same "
                        f"epoch {et} ({self.ObservatoryXYZ[obscode_cache_key]} vs {coords}); using the most "
                        f"recent. A difference this large may indicate a units/frame error."
                    )
            # Store (or refresh) the coordinates for this obscode and epoch.
            self.ObservatoryXYZ[obscode_cache_key] = coords

            # Optionally cache a user-supplied observer velocity. ADES permits the
            # velocity columns (vel1/vel2/vel3) only for space-based observers, so
            # we read them here, inside the moving-observer branch, reusing the
            # sys/ctr already validated for the position (issue #147). An
            # Earth-fixed observer is excluded: its velocity is Earth rotation,
            # which barycentricObservatoryRates derives from the position itself.
            if not earth_fixed:
                self._populate_observatory_velocity(obscode_cache_key, data)
        return obscode_cache_key

    def _populate_observatory_velocity(self, obscode_cache_key, data):
        """Cache an optional user-supplied geocentric observer velocity (km/s).

        ADES allows optional velocity columns (vel1/vel2/vel3) alongside the
        position of a space-based observer (issue #147). They share the
        position's reference frame (``sys``) and center (``ctr``), both already
        validated for the position in :meth:`populate_observatory`. We convert to
        km/s and store under the same per-epoch cache key as the position;
        :meth:`_barycentric_moving_observatory` then adds Earth's barycentric
        velocity to it. Velocity is optional: if the columns are absent or NaN we
        leave the cache untouched and fall back to Earth's velocity.

        Parameters
        ----------
        obscode_cache_key : str
            The per-epoch cache key the position was stored under.
        data : numpy structured array
            The observation row (already known to be a moving observer).
        """
        vel_fields = ("vel1", "vel2", "vel3")
        if not all(field in data.dtype.names for field in vel_fields):
            return
        vel = np.array([data["vel1"], data["vel2"], data["vel3"]], dtype=float)
        # Velocity is optional even when the columns exist (e.g. blank/NaN rows).
        if np.isnan(vel).any():
            return

        vel_km_s = self._obs_vel_to_km_s(vel, data["sys"])
        if obscode_cache_key in self.ObservatoryVel and not np.allclose(
            self.ObservatoryVel[obscode_cache_key], vel_km_s
        ):
            raise ValueError(
                f"Observatory velocity reported inconsistently at the same epoch for "
                f"cache key {obscode_cache_key}: previously "
                f"{self.ObservatoryVel[obscode_cache_key]}, now {vel_km_s} (km/s)."
            )
        self.ObservatoryVel[obscode_cache_key] = vel_km_s

    @staticmethod
    def _obs_vel_to_km_s(vel, sys):
        """Convert an ADES OBS_VEL observer velocity to km/s.

        Unit convention (matches the SPICE km/s state that
        :meth:`_barycentric_moving_observatory` uses for Earth):

        * ``ICRF_KM`` -> km/s (no conversion; SPICE-native)
        * ``ICRF_AU`` -> au/day -> km/s

        ``sys`` has already been validated to one of these two values in
        :meth:`populate_observatory`.
        """
        if sys == "ICRF_AU":
            return vel * AU_KM / (24 * 60 * 60)
        return vel

    @staticmethod
    def _has_ades_position(data):
        """Whether the row carries a usable ADES per-observation position.

        True only when all of ``sys``/``ctr``/``pos1``/``pos2``/``pos3`` are
        present and the three position components are finite. Used to let a
        user-supplied position override the JPL-Horizons lookup for a
        space-based observatory (issue #55).
        """
        fields = ("sys", "ctr", "pos1", "pos2", "pos3")
        if not all(field in data.dtype.names for field in fields):
            return False
        pos = np.array([data["pos1"], data["pos2"], data["pos3"]], dtype=float)
        return not np.isnan(pos).any()

    def _fetch_space_observatory_states(self, naif_id, jd_tdb_list):
        """Geocentric states of a spacecraft at the given JD(TDB) epochs.

        Thin wrapper around :func:`query_horizons_geocentric` -- a seam that
        tests monkeypatch so they never touch the network. The persistent
        (naif_id, jd) -> state cache is keyed under this observatory's cache
        directory, so it is shared across objects, processes, and runs.
        """
        return query_horizons_geocentric(naif_id, jd_tdb_list, cache_dir=self.cache_dir)

    def _populate_space_observatory(self, obscode, et, obscode_cache_key):
        """Resolve a space-based observatory's geocentric state via JPL Horizons.

        Stores the geocentric position (km) and velocity (km/s) under the
        per-epoch cache key, exactly as an ADES-supplied moving observer would,
        so :meth:`_barycentric_moving_observatory` then adds Earth's barycentric
        state to it (issue #55). A no-op if the key is already cached (e.g. warmed
        by :meth:`_prefetch_space_observatories`).
        """
        if obscode_cache_key in self.ObservatoryXYZ:
            return
        naif_id, _ = SPACE_OBSERVATORIES[obscode]
        jd = et_to_jd_tdb(et)
        pos_km, vel_km_s = self._fetch_space_observatory_states(naif_id, [jd])[jd]
        self.ObservatoryXYZ[obscode_cache_key] = np.asarray(pos_km, dtype=float)
        self.ObservatoryVel[obscode_cache_key] = np.asarray(vel_km_s, dtype=float)

    def _prefetch_space_observatories(self, data):
        """Warm the cache for space-based observatories, one request per spacecraft.

        Groups every epoch of each space-based obscode (that the user has not
        overridden with an explicit ADES position) and resolves them in a single
        batched JPL Horizons request, so a fit with N space-based observations
        makes one HTTP call per spacecraft rather than N (issue #55).
        """
        if "stn" not in data.dtype.names:
            return
        wanted = {}  # obscode -> {et: jd_tdb}
        for row in np.atleast_1d(data):
            obscode = row["stn"]
            if obscode not in SPACE_OBSERVATORIES or self._has_ades_position(row):
                continue
            et = row["et"]
            if self.create_obscode_cache_key(obscode, et) in self.ObservatoryXYZ:
                continue
            wanted.setdefault(obscode, {})[et] = et_to_jd_tdb(et)

        for obscode, et_to_jd in wanted.items():
            naif_id, _ = SPACE_OBSERVATORIES[obscode]
            states = self._fetch_space_observatory_states(naif_id, list(et_to_jd.values()))
            for et, jd in et_to_jd.items():
                pos_km, vel_km_s = states[jd]
                key = self.create_obscode_cache_key(obscode, et)
                self.ObservatoryXYZ[key] = np.asarray(pos_km, dtype=float)
                self.ObservatoryVel[key] = np.asarray(vel_km_s, dtype=float)

    def _barycentric_moving_observatory(self, et, obscode_cache_key):
        """Barycentric position and velocity (km, km/s) of a moving observatory.

        A fixed ground station's ObservatoryXYZ entry holds dimensionless
        parallax constants in the Earth-fixed frame, so
        barycentricObservatoryRates rotates it to J2000 and scales it by the
        Earth radius. A moving (e.g. space-based) observatory is different: its
        position is supplied per-observation as an explicit geocentric vector
        that populate_observatory has already stored in km and in the
        J2000/ICRF frame (from the sys/ctr/pos1..3 columns). It must therefore
        be added to Earth's barycentric position directly -- with no
        Earth-rotation and no Earth-radius scaling, both of which
        barycentricObservatoryRates would apply and which would misplace the
        observatory by a factor of the Earth radius (~6378x).

        The observatory's own geocentric velocity is used when the user supplies
        it via the ADES vel1/vel2/vel3 columns (cached in ObservatoryVel, km/s,
        issue #147): the barycentric velocity is then Earth's velocity plus the
        geocentric observer velocity, mirroring the position. When no velocity is
        supplied we fall back to Earth's barycentric velocity alone; the
        satellite's orbital velocity (~km/s) is then a small correction that only
        enters through aberration.
        """
        posvel, _ = spice.spkezr("EARTH", et, "J2000", "NONE", "SSB")
        earth_pos = np.array(posvel[0:3])  # km, J2000
        earth_vel = np.array(posvel[3:6])  # km/s, J2000
        obs_geocentric = np.array(self.ObservatoryXYZ[obscode_cache_key])  # km, J2000

        bary_pos = earth_pos + obs_geocentric
        obs_geocentric_vel = self.ObservatoryVel.get(obscode_cache_key)  # km/s or None
        if obs_geocentric_vel is not None:
            return bary_pos, earth_vel + obs_geocentric_vel
        return bary_pos, earth_vel

    def obscodes_to_barycentric(self, data):
        """
        Takes a structured array of observations and returns the barycentric positions and velocites
        of the observatories.

        This assumes that data must have a column 'et' representing the ephemeris time of each
        observation in TDB.

        Parameters
        ----------
        data : numpy structured array
            The data to process.

        Returns
        -------
        res : numpy structured array
            Representing the barycentric positions and velocities of the observatories in the data (x,y,z,vx,vy,vz).
        """
        if "stn" not in data.dtype.names:
            raise ValueError("The data must have a 'stn' field.")

        # Resolve any space-based observatories up front, batching all of a
        # spacecraft's epochs into a single JPL Horizons request (issue #55).
        self._prefetch_space_observatories(data)

        res = []
        for row in data:
            obscode = row["stn"]
            if not isinstance(obscode, str):
                raise ValueError(
                    f"observatory code {obscode} is not a string and instead has type {type(obscode)}"
                )
            et = row["et"]

            # Check if the observatory code is valid and populate the observatory coordinates
            # in the cache if it is not already present (such as for a moving observatory)
            obscode_cache_key = self.populate_observatory(obscode, et, row)

            # Use the observatory position to calculate the barycentric coordinates at the observed epoch
            if obscode_cache_key not in self.cached_obs:
                self.cached_obs[obscode_cache_key] = {}

            # Calculate the barycentric position and velocity of the observatory or fetch
            # it from the cache if it has already been calculated. A per-epoch cache
            # key (obscode != key) marks a moving observatory whose position was
            # supplied in the data; it must not go through the fixed-station transform.
            # A roving observer is the exception: its position changes per epoch,
            # so it has a per-epoch key, but it is Earth-fixed and does take the
            # fixed-station transform (issue #282).
            if obscode_cache_key == obscode or obscode_cache_key in self.ObservatoryEarthFixed:
                bary = barycentricObservatoryRates(et, obscode_cache_key, self)
            else:
                bary = self._barycentric_moving_observatory(et, obscode_cache_key)
            bary_obs_pos, bary_obs_vel = self.cached_obs[obscode_cache_key].setdefault(et, bary)

            # Create a structured array for our barycentric coordinates with appropriate dtypes.
            # Needed to adjust the units here.
            x, y, z = bary_obs_pos / AU_KM
            vx, vy, vz = bary_obs_vel * (24 * 60 * 60) / AU_KM
            output_dtype = [
                ("x", "<f8"),
                ("y", "<f8"),
                ("z", "<f8"),
                ("vx", "<f8"),
                ("vy", "<f8"),
                ("vz", "<f8"),
            ]
            res.append(np.array((x, y, z, vx, vy, vz), dtype=output_dtype))

        # Combine all of our results into a single structured array
        return np.array(res)


def get_format(data):
    """
    Get the orbit parameter format for this data.

    Parameters
    ----------
    data : numpy structured array
        The data to check.

    Returns
    -------
    str
        The format of the data.
    """

    if len(data) == 0:
        logger.error("Data is empty")
        raise ValueError("Data is empty")

    if "FORMAT" in data.dtype.names:
        # Find first valid format in the data
        for fmt in data["FORMAT"]:
            if fmt in ["BCART", "BCART_EQ", "BCOM", "BKEP", "CART", "COM", "KEP"]:
                return fmt
        logger.error("Data does not contain valid orbit format")
        raise ValueError("Data does not contain valid orbit format")
    else:
        logger.error("Data does not contain 'FORMAT' column")
        raise ValueError("Data does not contain 'FORMAT' column")


def skyplane_cov_to_radec_cov(cov_xx, cov_xy, cov_yy):
    """
    Convert a 2x2 sky-plane covariance into an on-sky error ellipse.

    The covariance is expressed in the local orthonormal tangent-plane basis
    used by predict, whose axes are the unit vectors in the directions of
    increasing RA (a great circle on the sky, i.e. already scaled by cos(dec))
    and increasing Dec. The error ellipse is therefore the eigen-decomposition
    of the 2x2 matrix; no cos(dec) scaling is applied (the input is already an
    on-sky covariance, not a covariance in RA/Dec coordinates).

    Parameters
    ----------
    cov_xx: numpy array
        (x, x) entry of the sky-plane covariance (radians^2); x is the
        great-circle RA direction.
    cov_xy: numpy array
        (x, y) entry of the sky-plane covariance (radians^2).
    cov_yy: numpy array
        (y, y) entry of the sky-plane covariance (radians^2); y is the Dec
        direction.

    Returns
    -----------
    numpy array
        semi-major axis of the error ellipse (arcsec)
    numpy array
        semi-minor axis of the error ellipse (arcsec)
    numpy array
        position angle of the major axis (degrees, North through East)
    """
    rad_to_arcsec = (180.0 / np.pi) * 3600.0

    # Eigenvalues of the symmetric 2x2 [[xx, xy], [xy, yy]].
    trace = cov_xx + cov_yy
    disc = np.sqrt(np.power(cov_xx - cov_yy, 2.0) + np.power(2.0 * cov_xy, 2.0))
    lambda_major = 0.5 * (trace + disc)
    lambda_minor = 0.5 * (trace - disc)

    # Guard against a tiny negative minor eigenvalue from floating-point error.
    a = np.sqrt(np.maximum(lambda_major, 0.0)) * rad_to_arcsec
    b = np.sqrt(np.maximum(lambda_minor, 0.0)) * rad_to_arcsec

    # Angle of the major axis from the RA (x) axis, reported North through East.
    PA = 90.0 - 0.5 * np.arctan2(2.0 * cov_xy, cov_xx - cov_yy) * 180.0 / np.pi

    return a, b, PA
