import logging
import os
from pathlib import Path
from typing import Literal
import numpy as np
import pandas as pd
import rebound, assist
from sorcha.ephemeris.simulation_setup import create_assist_ephemeris, generate_simulations

from layup.constants import MARSDEN_1973_GOFR
from layup.convert import get_output_column_names_and_types, convert
from layup.utilities.file_io import CSVDataReader, HDF5DataReader
from layup.utilities.file_io.file_output import write_csv, write_hdf5
from layup.utilities.data_processing_utilities import (
    get_format,
    process_data,
    resolve_num_workers,
)

# Coverage limits of the ASSIST planetary ephemeris, in the units the guards
# below actually compare against: **TDB days from J2000**, not MJD.
# ``generate_simulations`` sets ``sim.t = epoch - ephem.jd_ref`` with
# ``ephem.jd_ref = 2451545.0``, so ``sim.t`` is days from J2000 and these
# constants have to be in the same units to be meaningful.
#
#   +236455 -> JD 2688000.0 -> 2647-05-24
#   -163545 -> JD 2288000.0 -> 1552-03-25
#
# which is ``linux_p1550p2650.440`` (1550-2650) with a margin at each end.
#
# WARNING: these are hardcoded to the DEFAULT kernel. A run configured with a
# different planetary ephemeris -- the ``de440.bsp`` swap that lets observations
# before 1849 be reduced, for instance -- has different coverage, and these
# guards would then be wrong in whichever direction the kernel is narrower.
# ASSIST gained ``assist_ephem_time_bounds()`` upstream, which would let these
# be queried from the loaded ephemeris instead; it is not in a released
# ``assist`` yet (1.2.3 does not export the symbol), so they stay hardcoded.
ASSIST_TIMEFRAME_MAX_J2000_DAYS = 236455
ASSIST_TIMEFRAME_MIN_J2000_DAYS = -163545

# Heliocentric distance (au) at which a comet's "original"/"future" barycentric
# orbit is evaluated. Far enough from the Sun that planetary perturbations are
# negligible, so the osculating elements there represent the orbit before (or
# after) its passage through the planetary region. The integration in this
# module marches each comet out to this distance.
REFERENCE_DISTANCE_AU = 250.0

# Optional non-gravitational inputs, one value per comet. ``A1``, ``A2`` and
# ``A3`` are the radial, transverse and normal amplitudes in au/d^2. The g(r)
# law takes ASSIST's parameterization
#
#     g(r) = alpha * (r/r0)^-nm * (1 + (r/r0)^nn)^-nk
#
# and its five parameters may be given per comet in the columns below. When
# the amplitudes are given without a law, the standard water-ice law of
# Marsden, Sekanina & Yeomans (1973) is used. A comet whose amplitudes are
# missing, NaN, or all zero is integrated with gravity only, exactly as before.
#
# Only symmetric laws are supported: ASSIST has no time offset of g(r) about
# perihelion (the DT of asymmetric solutions such as the CODE Catalogue's CT
# and NT types).
NONGRAV_COLUMNS = ("A1", "A2", "A3")
GOFR_COLUMNS = ("alpha", "nm", "nn", "nk", "r0")

logger = logging.getLogger(__name__)

INPUT_READERS = {
    "csv": CSVDataReader,
    "hdf5": HDF5DataReader,
}


def _remove_spc(data):
    """
    Removes comets that cannot have an original orbit at the reference distance.

    Only an elliptic orbit whose perihelion already lies beyond
    ``REFERENCE_DISTANCE_AU`` is removed here. An earlier version also removed
    every elliptic orbit whose osculating barycentric semimajor axis was below
    that distance. That test does not decide whether a comet reaches it: near
    perihelion the osculating barycentric orbit is not the orbit the comet came
    in on, and all 35 comets of the CODE comparison sample that it removed do
    reach 250 au on the way in. Whether a comet reaches the reference distance
    is now decided by the integration, and one that turns at aphelion short of
    it is reported as NaN.

    Parameters
    ----------
    data : numpy structured array
        The data to remove SPCs from.

    Returns
    -------
    data : numpy structured array
        The data with SPCs removed.
    """

    # Convert to BCOM if not already
    if get_format(data) != "BCOM":
        data_BCOM = convert(
            data,
            convert_to="BCOM",
        )
    else:
        data_BCOM = data
    to_delete = []
    for i in range(len(data_BCOM)):
        if data_BCOM["e"][i] < 1:
            if data_BCOM["q"][i] > REFERENCE_DISTANCE_AU:
                to_delete.append(i)
    data = np.delete(data, to_delete)

    return data


def _assist_integrate(sim, ex, dt, ephem, Mtot, include_assist=True):
    """
    Integrates the simulation across a specified time, and returns the orbits before and after integrating.

    Parameters
    ----------
    sim : REBOUND simulation
        The data to use comet function on.
    ephem : ASSIST Ephem Object
        The ASSIST Ephemeris.
    ex : ASSIST Extras object
        The ASSIST extras.
    dt : int
        The timestep to integrate across.
    include_assist : bool, optional
        If True, the simulation will run the integration through ASSIST, otherwise it will be a pure REBOUND integration. Default is True.

    Returns
    -------
    oi : REBOUND Orbit instance
        The orbit of the simulated particle before integration.
    of : REBOUND Orbit instance
        The orbit of the simulated particle after integration.
    sim : REBOUND simulation
        The simulation after integration.
    """
    sim.dt = dt
    primary = rebound.Particle(m=Mtot)
    oi = sim.particles[-1].orbit(primary=primary)

    if include_assist:
        ex.integrate_or_interpolate(sim.t + dt)

    else:
        sim.integrate(sim.t + dt)

    of = sim.particles[-1].orbit(primary=primary)

    return oi, of, sim


def _direction_of_integration(sim, ex, step, ephem, Mtot, include_assist=True):
    """
    Determines if the simulation is approaching or receding from d=250au, and from this sets the timestep to be positive or negative in order to approach this distance.

    Parameters
    ----------
    sim : REBOUND simulation
        The data to use comet function on.
    ex : ASSIST Extras object
        The ASSIST extras.
    step : int
        The timestep to integrate across.
    ephem : ASSIST Ephem Object
        The ASSIST Ephemeris.
    include_assist : bool, optional
        If True, the simulation will run the integration through ASSIST, otherwise it will be a pure REBOUND integration. Default is True.

    Returns
    -------
    dt : int
        The timestep modified to be positive or negative, depending on the direction the comet must be integrated to get to d=250au
    oi : REBOUND Orbit instance
        The orbit of the simulated particle before integration.
    of : REBOUND Orbit instance
        The orbit of the simulated particle after integration.
    """

    convert_to_rebound = False
    oi, of, sim = _assist_integrate(
        sim, ex, step, ephem, Mtot, include_assist=include_assist
    )  # Get initial values of oi, of
    if oi.d < of.d:
        # Moving outwards initially
        dt = -abs(step)
        oi, of, sim = _assist_integrate(sim, ex, dt, ephem, Mtot, include_assist=include_assist)

        while of.d < oi.d and sim.t > ASSIST_TIMEFRAME_MIN_J2000_DAYS:  # Returns to its perihelion
            oi, of, sim = _assist_integrate(sim, ex, dt, ephem, Mtot, include_assist=include_assist)
        if sim.t < ASSIST_TIMEFRAME_MIN_J2000_DAYS:
            convert_to_rebound = True

    else:
        # Moving inwards; if already passed 250au go back, otherwise go forward
        if of.d > REFERENCE_DISTANCE_AU:
            dt = abs(step)

        else:
            dt = -abs(step)
            oi, of, sim = _assist_integrate(sim, ex, dt, ephem, Mtot, include_assist=include_assist)
    if convert_to_rebound:
        sim = assist.simulation_convert_to_rebound(sim, ephem)
        while of.d < oi.d:  # Returns to its perihelion
            oi, of, sim = _assist_integrate(sim, ex, dt, ephem, Mtot, include_assist=include_assist)

    return dt, oi, of


def _nongrav_parameters(row):
    """
    The non-gravitational amplitudes and g(r) law of one comet, or None.

    Parameters
    ----------
    row : pandas Series
        One comet's input row.

    Returns
    -------
    None, or a tuple (amplitudes, law): the three amplitudes in au/d^2 and the
    ``[alpha, nm, nn, nk, r0]`` law. None when the comet carries no
    non-gravitational amplitude, so that it is integrated with gravity only.
    """
    if not all(c in row.index for c in NONGRAV_COLUMNS):
        return None
    amps = np.array([row[c] for c in NONGRAV_COLUMNS], dtype=float)
    amps = np.where(np.isnan(amps), 0.0, amps)
    if not np.any(amps):
        return None
    law = MARSDEN_1973_GOFR
    if all(c in row.index for c in GOFR_COLUMNS):
        given = np.array([row[c] for c in GOFR_COLUMNS], dtype=float)
        if np.all(np.isfinite(given)):
            law = tuple(given)
        elif np.any(np.isfinite(given)):
            raise ValueError(
                f"{row.name}: give all five g(r) parameters {GOFR_COLUMNS} or none of them, not {given}"
            )
    return amps, law


def _set_nongrav(ex, params):
    """Switch on ASSIST's non-gravitational force for the comet in ``ex``."""
    amps, law = params
    ex.forces = ex.forces + ["NON_GRAVITATIONAL"]
    for name, value in zip(("alpha", "nm", "nn", "nk", "r0"), law):
        setattr(ex, name, float(value))
    # One real particle and no variational particles: three entries.
    ex.particle_params = np.array(amps, dtype=float)


def _reached_reference(dt, of):
    """Whether an integration in direction ``dt`` ended at the reference distance."""
    if dt > 0:
        return of.d <= REFERENCE_DISTANCE_AU
    return of.d >= REFERENCE_DISTANCE_AU


def _apply_comet(data, args, aux=None, cache_dir=None, primary_id_column_name=None):
    """
    Determines original orbit for comets

    Parameters
    ----------
    data : numpy structured array
        The data to use comet function on.
    args : argparse
        The argparse object that was created when running from the CLI.
    aux : AuxiliaryConfigs object
        The LayUp auxiliary arguments
    cache_dir : str, optional
        The base directory for downloaded files.
    primary_id_column_name : str, optional
        The name of the column in the data that contains the primary ID of the object.

    Returns
    -------
    output : numpy structured array
        The comet data output
    """

    # Check for short period comets, remove them
    data = _remove_spc(data)
    ephem, Msun, Mtot = create_assist_ephemeris(args, aux)

    output = {objid: (np.nan, np.nan, np.nan, np.nan) for objid in data["ObjID"]}

    # Convert to pandas to use generate_simulations
    cols = data.dtype.names
    orbit_df = pd.DataFrame(data, columns=cols, index=data["ObjID"])
    sim_dict = generate_simulations(ephem, Msun, Mtot, orbit_df, args)
    step = 10  # Guess to begin with
    rebound_only = []

    for comet in sim_dict:

        sim = sim_dict[comet]["sim"]
        ex = sim_dict[comet]["ex"]
        ng = _nongrav_parameters(orbit_df.loc[comet])
        if ng is not None:
            _set_nongrav(ex, ng)

        dt, oi, of = _direction_of_integration(
            sim, ex, step, ephem, Mtot
        )  # Decide whether to go backwards in time or forwards

        if dt > 0:
            while of.d > REFERENCE_DISTANCE_AU and oi.d > of.d and sim.t < ASSIST_TIMEFRAME_MAX_J2000_DAYS:
                oi, of, sim = _assist_integrate(sim, ex, dt, ephem, Mtot, include_assist=True)

        else:
            while of.d < REFERENCE_DISTANCE_AU and oi.d < of.d and sim.t > ASSIST_TIMEFRAME_MIN_J2000_DAYS:
                oi, of, sim = _assist_integrate(sim, ex, dt, ephem, Mtot, include_assist=True)

        if sim.t >= ASSIST_TIMEFRAME_MAX_J2000_DAYS or sim.t <= ASSIST_TIMEFRAME_MIN_J2000_DAYS:
            if ng is not None:
                # The pure-REBOUND continuation below has no non-gravitational
                # force; a gravity-only answer would be silently wrong.
                logger.warning(
                    f"{comet} has exceeded the timeframe of the ASSIST Ephemeris; its "
                    "non-gravitational force cannot be carried into the REBOUND-only "
                    "continuation, so no original orbit is reported"
                )
                continue
            # If comet goes outside assist timeframe, continue the simulation in pure rebound
            rebound_only.append(comet)
            logger.warning(f"{comet} has exceeded the timeframe of the ASSIST Ephemeris")
        elif not _reached_reference(dt, of):
            logger.warning(
                f"{comet} turns at {of.d:.1f} au without reaching {REFERENCE_DISTANCE_AU} au; "
                "no original orbit is reported"
            )
        else:
            output[comet] = (1 / of.a, of.a, of.d, of.e)

    # Repeat steps as before, only as a rebound simulation
    sim_dict = generate_simulations(ephem, Msun, Mtot, orbit_df[orbit_df["ObjID"].isin(rebound_only)], args)
    step = 10
    for comet in rebound_only:
        logger.info(f"Running rebound only for {comet}")
        sim = sim_dict[comet]["sim"]
        ex = sim_dict[comet]["ex"]

        primary = ephem.get_particle("sun", sim.t)
        oi = sim.particles[-1].orbit(primary=primary).d
        sim = assist.simulation_convert_to_rebound(sim, ephem)
        primary = ephem.get_particle("sun", sim.t)
        of = sim.particles[-1].orbit(primary=primary).d
        dt, oi, of = _direction_of_integration(
            sim, ex, step, ephem, Mtot, include_assist=False
        )  # Decide whether to go backwards in time or forwards

        if dt > 0:
            while of.d > REFERENCE_DISTANCE_AU and oi.d > of.d:
                oi, of, sim = _assist_integrate(sim, ex, dt, ephem, Mtot, include_assist=False)

        else:
            while of.d < REFERENCE_DISTANCE_AU and oi.d < of.d:
                oi, of, sim = _assist_integrate(sim, ex, dt, ephem, Mtot, include_assist=False)
        if _reached_reference(dt, of):
            output[comet] = (1 / of.a, of.a, of.d, of.e)
        else:
            logger.warning(
                f"{comet} turns at {of.d:.1f} au without reaching {REFERENCE_DISTANCE_AU} au; "
                "no original orbit is reported"
            )

    # turn output into an array
    output = np.array(
        [tuple([comet, *output[comet]]) for comet in output],
        dtype=[
            ("ObjID", "<U16"),
            ("inv_ao", float),
            ("ao_barycentric", float),
            ("d_ao", float),
            ("e_ao", float),
        ],
    )

    if args.code_format:  # Put into same format as CODE Catalogue, if requested
        output["inv_ao"] *= 1e6
        output.dtype.names = ("ObjID", "inv_ao_CODE", "ao_barycentric", "d_ao", "e_ao")

    return output


def comet(data, num_workers=1, cache_dir=None, primary_id_column_name="ObjID", args=None, aux=None):
    """
    _apply_comet wrapper with support for parallel processing

    Parameters
    ----------
    data : numpy structured array
        The data to use comet function on.
    num_workers : int, optional (default=1)
        The number of workers to use for parallel processing.
    primary_id_column_name : str, optional (default="ObjID")
        The name of the column in the data that contains the primary ID of the object.

    Returns
    -------
    data : numpy structured array
        The comet data output
    """
    if num_workers == 1:
        return _apply_comet(
            data, args, cache_dir=cache_dir, primary_id_column_name=primary_id_column_name, aux=aux
        )
    # Parallelize the conversion of the data across the requested number of workers
    return process_data(
        data,
        num_workers,
        _apply_comet,
        args=args,
        cache_dir=cache_dir,
        primary_id_column_name=primary_id_column_name,
        aux=aux,
    )


def comet_cli(
    input: str,
    output_file: str,
    file_format: Literal["csv", "hdf5"] = "csv",
    chunk_size: int = 10_000,
    num_workers: int = -1,
    cli_args: dict = None,
    aux=None,
):
    """
    Determines original orbit for comets with support for parallel processing.

    Note that the output file will be written in the caller's current working directory.

    Parameters
    ----------
    input : str
        The path to the input file.
    output_file_stem : str
        The stem of the output file.
    file_format : str, optional (default="csv")
        The format of the output file. Must be one of: "csv", "hdf5"
    chunk_size : int, optional (default=10_000)
        The number of rows to read in at a time.
    num_workers : int, optional (default=-1)
        The number of workers to use for parallel processing of the individual
        chunk. If -1, the number of workers will be set to the number of CPUs on
        the system.
    cli_args : argparse, optional (default=None)
        The argparse object that was created when running from the CLI.
    """

    input_file = Path(input)

    primary_id_column_name = cli_args.primary_id_column_name if cli_args else "ObjID"

    num_workers = resolve_num_workers(num_workers)

    # Open the input file and read the first line
    reader_class = INPUT_READERS.get(file_format)
    if reader_class is None:
        logger.error(f"Invalid file format: {file_format}. Must be one of: 'csv', 'hdf5'.")
        raise ValueError(f"Invalid file format: {file_format}. Must be one of: 'csv', 'hdf5'.")

    sample_reader = reader_class(
        input_file,
        format_column_name="FORMAT",
        primary_id_column_name=primary_id_column_name,
    )

    sample_data = sample_reader.read_rows(block_start=0, block_size=1)

    # Check orbit format in the file
    input_format = get_format(sample_data)

    # Reopen the file now that we know the input format and can validate the column names
    required_columns_names, _ = get_output_column_names_and_types(
        primary_id_column_name,
        has_covariance=False,  # Change for function
        extra_cols_to_keep=[],
    )

    required_columns = required_columns_names[input_format]
    full_reader = reader_class(
        input_file,
        format_column_name="FORMAT",
        primary_id_column_name=primary_id_column_name,
        required_column_names=required_columns,
    )

    # Calculate the start and end indices for each chunk, as a list of tuples
    # of the form (start, end) where start is the starting index of the chunk
    # and the last index of the chunk + 1.
    total_rows = full_reader.get_row_count()
    chunks = [(i, min(i + chunk_size, total_rows)) for i in range(0, total_rows, chunk_size)]

    cache_dir = cli_args.ar_data_file_path if cli_args else None

    for chunk_start, chunk_end in chunks:
        # Read the chunk of data
        chunk_data = full_reader.read_rows(block_start=chunk_start, block_size=chunk_end - chunk_start)
        if get_format(chunk_data) != "COM":
            keep = [
                (c, "f8") for c in NONGRAV_COLUMNS + GOFR_COLUMNS if c in chunk_data.dtype.names
            ]
            chunk_data = convert(
                chunk_data,
                convert_to="COM",
                num_workers=num_workers,
                cache_dir=cache_dir,
                primary_id_column_name=primary_id_column_name,
                extra_cols_to_keep=keep,
            )
        # Parallelize conversion of this chunk of data.
        comet_data = comet(
            chunk_data,
            num_workers=num_workers,
            cache_dir=cache_dir,
            primary_id_column_name=primary_id_column_name,
            args=cli_args,
            aux=aux,
        )
        # Write out the converted data in in the requested file format.
        if file_format == "hdf5":
            write_hdf5(comet_data, output_file, key="data")
        else:
            write_csv(comet_data, output_file)

    logger.info(f"Data has been written to {output_file}")
