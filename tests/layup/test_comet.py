import argparse
import os

import pytest
import rebound
import numpy as np
from numpy.testing import assert_allclose, assert_equal
from layup.comet import _remove_spc, _assist_integrate, _direction_of_integration, _apply_comet, comet_cli
from layup.utilities.data_utilities_for_tests import get_test_filepath, layup_cli
from layup.utilities.file_io.CSVReader import CSVDataReader
import pandas as pd
import assist
from sorcha.ephemeris.simulation_setup import create_assist_ephemeris, generate_simulations
from layup.utilities.layup_configs import (
    LayupConfigs,
)
from argparse import Namespace

from layup.utilities.data_processing_utilities import layup_furnish_spiceypy


def test_remove_spc(tmpdir):
    """_remove_spc removes only elliptic orbits whose perihelion lies beyond 250 au.

    It used to remove every elliptic orbit with an osculating barycentric
    semimajor axis below 250 au as well. That dropped 35 comets of the CODE
    comparison sample, every one of which reaches 250 au on the way in and
    matches the Catalogue's original 1/a to within one sigma.
    """
    os.chdir(tmpdir)
    data = CSVDataReader(get_test_filepath("code_LPCs.csv"), "csv", primary_id_column_name="ObjID").read_rows()
    assert len(_remove_spc(data)) == len(data)

    far = data[:2].copy()
    far["q"] = [300.0, 1.0]
    far["e"] = [0.5, 0.5]  # the first is elliptic with q beyond 250 au
    kept = _remove_spc(far)
    assert list(kept["ObjID"]) == [far["ObjID"][1]]


@pytest.mark.parametrize(
    "time_step, index, include_assist",
    [
        (0.5, 0, True),
        (1, 23, True),
        (2, 56, True),
        (2.5, 79, True),
        (-1, 101, True),
        (0, 203, True),
        (10, 45, False),
        (0.01, 324, False),
        (20, 580, False),
        (-5, 4, False),
        (-10, 305, False),
        (-100, -1, False),
    ],
)
def test_assist_integrate(tmpdir, index, time_step, include_assist):
    "Test the function _assist_integrate to make sure it integrates forward or backwards in time as expected."
    os.chdir(tmpdir)

    data = CSVDataReader(
        get_test_filepath("COM_LPCs_NEW.csv"), "csv", primary_id_column_name="ObjID"
    ).read_rows()

    args = Namespace(
        input="IGNORE_ME",
        ar_data_file_path=None,
        config=None,
        chunk=10000,
        force=True,
        i="csv",
        o="cometed_output",
        n=1,
        primary_id_column_name="ObjID",
    )
    aux = LayupConfigs().auxiliary

    ephem, Msun, Mtot = create_assist_ephemeris(args, aux)

    # Convert to pandas to use generate_simulations
    cols = data.dtype.names
    orbit_df = pd.DataFrame(data, columns=cols, index=data["ObjID"])
    sim_dict = generate_simulations(ephem, Msun, Mtot, orbit_df, args)
    sim = sim_dict[data[index]["ObjID"]]["sim"]
    ex = sim_dict[data[index]["ObjID"]]["ex"]

    if include_assist == False:
        sim = assist.simulation_convert_to_rebound(sim, ephem)

    initial = sim.particles[-1].xyz
    sim.dt = time_step

    oi, of, sim = _assist_integrate(sim, ex, time_step, ephem, Mtot, include_assist=include_assist)
    initial_orbit, final_orbit = oi.a, of.a

    final = sim.particles[-1].xyz

    # Once we find the returned values, compare that to what we get if we manually set up a rebound simulation (if include_assist is False, compare it to an assist simulation instead)
    sim_dict_check = generate_simulations(ephem, Msun, Mtot, orbit_df, args)
    sim_check = sim_dict_check[data[index]["ObjID"]]["sim"]

    initial_check = sim_check.particles[-1].xyz
    sim_check.dt = time_step
    primary = rebound.Particle(m=Mtot)

    if include_assist == True:
        sim_check = assist.simulation_convert_to_rebound(sim_check, ephem)
        initial_check = sim_check.particles[-1].xyz
        initial_orbit_check = sim_check.particles[-1].orbit(primary=primary).a
        sim_check.integrate(sim_check.t + time_step)  # Want to integrate to the same time as the function

    else:
        initial_orbit_check = sim_check.particles[-1].orbit(primary=primary).a
        sim_check.integrate(sim_check.t + time_step)
    final_check = sim_check.particles[-1].xyz
    final_orbit_check = sim_check.particles[-1].orbit(primary=primary).a

    assert_equal(np.array(initial), np.array(initial_check))
    assert_equal(sim.t, sim_check.t)
    assert_allclose(np.array(final), np.array(final_check), rtol=2e-7)
    assert_allclose(
        np.array([initial_orbit, final_orbit]), np.array([initial_orbit_check, final_orbit_check]), rtol=1e-2
    )


def test_direction_of_integration(tmpdir):
    "Test the function direction_of_integration to make sure it returns the correct direction in time for the 4 different comet positions"
    os.chdir(tmpdir)

    data = CSVDataReader(
        get_test_filepath("comets_various_positions.csv"), "csv", primary_id_column_name="ObjID"
    ).read_rows()

    class FakeCliArgs:
        def __init__(self, g=None):
            self.primary_id_column_name = "ObjID"
            self.n = 1
            self.chunk = 10000
            self.ar_data_file_path = None
            self.force = True
            self.code_format = True

    args = FakeCliArgs()
    aux = LayupConfigs().auxiliary

    ephem, Msun, Mtot = create_assist_ephemeris(args, aux)

    cols = list(data.dtype.names)
    cols.pop(-1)  # remove the check stored in the last column
    orbit_df = pd.DataFrame(data, columns=cols, index=data["ObjID"])

    sim_dict = generate_simulations(ephem, Msun, Mtot, orbit_df, args)
    for comet in range(len(data)):
        sim = sim_dict[data[comet]["ObjID"]]["sim"]
        ex = sim_dict[data[comet]["ObjID"]]["ex"]
        dt, oi, of = _direction_of_integration(sim, ex, 1, ephem, Mtot, include_assist=True)
        assert dt == data["expected_step"][comet]


def test_apply_comet(tmpdir):
    "Test _apply_comet against LPCs from the CODE Catalogue."
    os.chdir(tmpdir)

    data = CSVDataReader(
        get_test_filepath("code_LPCs.csv"), "csv", primary_id_column_name="ObjID"
    ).read_rows()

    # Each comet is a ~300-year backward ASSIST integration out to 250 AU
    # (~0.7 s/comet), so the full 369-object catalogue takes ~4 minutes.  For CI,
    # exercise a representative subset by default; set LAYUP_SLOW_TESTS=1 to run
    # the whole catalogue.  (The deep-time integration also approaches the JPL
    # ephemeris floor -- see ASSIST_ephemeris_time_bounds notes.)
    if not os.environ.get("LAYUP_SLOW_TESTS"):
        data = data[:12]

    class FakeCliArgs:
        def __init__(self, g=None):
            self.primary_id_column_name = "ObjID"
            self.n = 1
            self.chunk = 10000
            self.ar_data_file_path = None
            self.force = True
            self.code_format = True

    args = FakeCliArgs()
    aux = LayupConfigs().auxiliary
    output = _apply_comet(data, args, aux, primary_id_column_name="ObjID")

    # Read in expected output
    expected = CSVDataReader(
        get_test_filepath("code_LPCs_originals.csv"), "csv", primary_id_column_name="ObjID"
    ).read_rows()

    # Compare inv_ao to the CODE Catalogue for each comet, in units of the
    # catalogue's OWN quoted uncertainty.
    #
    # The previous tolerance was atol=1000 in units of 1e-6/au, against a median
    # agreement of 0.0095 and a median catalogue uncertainty of 2.12 -- roughly
    # a hundred thousand times looser than the quantity it checked, so the
    # integration could have been badly wrong and this would still have passed
    # (issue #508).
    #
    # An absolute tolerance is also the wrong instrument, because the
    # catalogue's uncertainty spans three orders of magnitude across the sample.
    # C/1980 E1 differs by 2.28 against a quoted sigma of 5.16 -- half a sigma,
    # not a failure -- while C/2010 U3 differs by 1.58 against 0.29, which is
    # five. `dinv_ao` is published beside `inv_ao` precisely so that this
    # comparison can be made properly.
    #
    # Over the full 369-comet sample every comet is within six sigma except
    # the two in KNOWN_NONGRAV below. Nine rows (including those two) carry the
    # Catalogue's version 3.4.0 preferred solution, inputs and original 1/a
    # together, with C/2009 F4 and C/2010 U3 integrated with the Catalogue's
    # own non-gravitational parameters.
    TOL_SIGMA = 6.0
    KNOWN_NONGRAV = {"C/2020 S4", "C/2007 Q3"}

    z = []
    for comet in output["ObjID"]:
        i_test = np.where(output["ObjID"] == comet)[0][0]
        i_expected = np.where(expected["ObjID"] == comet)[0][0]
        delta = float(output[i_test]["inv_ao_CODE"]) - float(expected[i_expected]["inv_ao"])
        sigma = float(expected[i_expected]["dinv_ao"])
        if sigma <= 0:
            continue
        z.append(abs(delta) / sigma)
        if str(comet) in KNOWN_NONGRAV:
            # The Catalogue's preferred solutions for these two are ASYMMETRIC
            # non-gravitational models (types CT and NT), with g(r) shifted in
            # time about perihelion. ASSIST has no such shift, so they are
            # integrated with gravity only. Excluded from the bound, not from
            # the comparison -- see the test below, which asserts they remain
            # discrepant.
            continue
        assert abs(delta) <= TOL_SIGMA * sigma, (
            f"{comet}: original 1/a differs from the CODE Catalogue by {delta:.3f} "
            f"= {abs(delta) / sigma:.1f} sigma of its quoted {sigma:.3f}"
        )

    # A per-comet bound is loose by construction; this catches a systematic
    # drift that leaves every individual comet inside it.
    assert np.median(z) < 0.05, f"median agreement degraded to {np.median(z):.4f} sigma"


def test_comet_output(tmpdir):
    "Test that running layup comet as a user would returns the expected output"
    import subprocess
    from pathlib import Path

    os.chdir(tmpdir)

    test_filename = "demo_comet.csv"
    input_file = Path(get_test_filepath(test_filename))
    temp_out_file = f"test_output{input_file.stem}"

    # The demo comet fixture is keyed by ObjID; comet's -pid now defaults to
    # provID (CLI-consistency), so pass -pid ObjID explicitly.
    result = subprocess.run(
        layup_cli("comet", str(input_file), "-f", "--stem", str(temp_out_file), "-pid", "ObjID")
    )

    assert result.returncode == 0

    result_file = Path(f"{tmpdir}/{temp_out_file}.csv")
    assert result_file.exists

    # Create a new CSV reader to read in our output file
    output_csv_reader = CSVDataReader(str(result_file), "csv", primary_id_column_name="ObjID")
    output_data = output_csv_reader.read_rows()

    # Read in the known output
    known_output_file = get_test_filepath("demo_comet_expected.csv")
    known_output_csv_reader = CSVDataReader(known_output_file, "csv", primary_id_column_name="ObjID")
    known_data = known_output_csv_reader.read_rows()

    # Comets that turn at aphelion short of 250 au are reported as NaN (39 of
    # the demo set); those rows must stay NaN.
    assert list(output_data["ObjID"]) == list(known_data["ObjID"])
    assert np.allclose(output_data["inv_ao"], known_data["inv_ao"], equal_nan=True)
    assert np.allclose(output_data["ao_barycentric"], known_data["ao_barycentric"], rtol=2e-4, equal_nan=True)
    assert np.allclose(output_data["d_ao"], known_data["d_ao"], equal_nan=True)
    assert np.allclose(output_data["e_ao"], known_data["e_ao"], equal_nan=True)


# --- Ephemeris coverage guards: units (#563) --- #
#
# The guards in comet.py compare against `sim.t`, which `generate_simulations`
# sets to `epoch - ephem.jd_ref` with `jd_ref = 2451545.0`. So the constants are
# TDB days from J2000, not MJD, and the old `_MJD` names said otherwise. These
# pin the units: read as MJD the same integers land in the wrong millennium.

JD_REF = 2451545.0  # ephem.jd_ref, the J2000 epoch `sim.t` is measured from
MJD_OFFSET = 2400000.5


def _jd_to_year(jd):
    """Gregorian year of a Julian date, good to a day -- enough to pin a unit."""
    z = int(jd + 0.5)
    alpha = int((z - 1867216.25) / 36524.25)
    a = z + 1 + alpha - int(alpha / 4)
    b = a + 1524
    c = int((b - 122.1) / 365.25)
    e = int((b - int(365.25 * c)) / 30.6001)
    month = e - 1 if e < 14 else e - 13
    return c - 4716 if month > 2 else c - 4715


def test_timeframe_constants_are_days_from_j2000():
    """They must convert to the coverage of `linux_p1550p2650.440` (1550-2650)."""
    from layup.comet import (
        ASSIST_TIMEFRAME_MAX_J2000_DAYS,
        ASSIST_TIMEFRAME_MIN_J2000_DAYS,
    )

    assert _jd_to_year(JD_REF + ASSIST_TIMEFRAME_MIN_J2000_DAYS) == 1552
    assert _jd_to_year(JD_REF + ASSIST_TIMEFRAME_MAX_J2000_DAYS) == 2647


def test_timeframe_constants_are_not_mjd():
    """The unit error this guards against: read as MJD they are absurd, and the
    lower bound is not even representable as a date."""
    from layup.comet import (
        ASSIST_TIMEFRAME_MAX_J2000_DAYS,
        ASSIST_TIMEFRAME_MIN_J2000_DAYS,
    )

    assert ASSIST_TIMEFRAME_MIN_J2000_DAYS < 0, "an MJD cannot be negative here"
    as_mjd_year = _jd_to_year(MJD_OFFSET + ASSIST_TIMEFRAME_MAX_J2000_DAYS)
    assert as_mjd_year != 2647, "reading the constant as an MJD must not give the kernel's end"


def test_timeframe_constants_match_sim_t_units():
    """`sim.t` is `epoch - jd_ref`, so a date inside coverage must fall inside
    the guards when expressed the same way -- the comparison the code makes."""
    from layup.comet import (
        ASSIST_TIMEFRAME_MAX_J2000_DAYS,
        ASSIST_TIMEFRAME_MIN_J2000_DAYS,
    )

    for jd in (2288001.0, 2451545.0, 2687999.0):  # just inside, J2000, just inside
        sim_t = jd - JD_REF
        assert ASSIST_TIMEFRAME_MIN_J2000_DAYS < sim_t < ASSIST_TIMEFRAME_MAX_J2000_DAYS

    for jd in (2287999.0, 2688001.0):  # just outside each end
        sim_t = jd - JD_REF
        assert not (ASSIST_TIMEFRAME_MIN_J2000_DAYS < sim_t < ASSIST_TIMEFRAME_MAX_J2000_DAYS)


@pytest.mark.skipif(
    not os.environ.get("LAYUP_SLOW_TESTS"),
    reason="needs the full catalogue; neither object is in the 12-comet CI subset",
)
def test_apply_comet_nongrav_comets_remain_discrepant(tmpdir):
    """The two comets excluded from the bound must stay discrepant (#508).

    They are excluded because the Catalogue's preferred solutions for them use
    asymmetric non-gravitational models that ASSIST cannot integrate, and they
    are run with gravity only -- not because they are inconvenient. If either
    ever agrees, the reason matters: it would mean either that asymmetric
    non-gravitational laws had been introduced, or that something had changed
    which makes the disagreement disappear for the wrong reason. Both should be
    noticed rather than silently absorbed.
    """
    os.chdir(tmpdir)

    data = CSVDataReader(
        get_test_filepath("code_LPCs.csv"), "csv", primary_id_column_name="ObjID"
    ).read_rows()
    expected = CSVDataReader(
        get_test_filepath("code_LPCs_originals.csv"), "csv", primary_id_column_name="ObjID"
    ).read_rows()

    class FakeCliArgs:
        primary_id_column_name = "ObjID"
        n = 1
        chunk = 10000
        ar_data_file_path = None
        force = True
        code_format = True

    output = _apply_comet(data, FakeCliArgs(), LayupConfigs().auxiliary, primary_id_column_name="ObjID")

    for comet in ("C/2020 S4", "C/2007 Q3"):
        i = np.where(output["ObjID"] == comet)[0]
        j = np.where(expected["ObjID"] == comet)[0]
        assert len(i) and len(j), f"{comet} missing from the sample"
        delta = float(output[i[0]]["inv_ao_CODE"]) - float(expected[j[0]]["inv_ao"])
        sigma = float(expected[j[0]]["dinv_ao"])
        assert abs(delta) > 6.0 * sigma, (
            f"{comet} now agrees to {abs(delta) / sigma:.1f} sigma. If asymmetric "
            f"non-gravitational laws were added, move it out of KNOWN_NONGRAV and tighten "
            f"the bound; if not, find out why the disagreement went away."
        )


class _CometArgs:
    primary_id_column_name = "ObjID"
    n = 1
    chunk = 10000
    ar_data_file_path = None
    force = True
    code_format = True


def test_apply_comet_nongrav(tmpdir):
    """Non-gravitational amplitudes and g(r) law reproduce the CODE Catalogue.

    C/2009 F4 and C/2010 U3 carry the Catalogue's preferred non-gravitational
    solutions (type NC: symmetric CO-like law, alpha 0.01, m -2, n 3, k -2.6,
    r0 10 au). With their A1-A3 the integration matches the Catalogue's
    original 1/a to a few hundredths of its sigma; with gravity only it misses
    by 12.7 and 6.5 sigma.
    """
    os.chdir(tmpdir)
    data = CSVDataReader(get_test_filepath("code_LPCs.csv"), "csv", primary_id_column_name="ObjID").read_rows()
    expected = CSVDataReader(
        get_test_filepath("code_LPCs_originals.csv"), "csv", primary_id_column_name="ObjID"
    ).read_rows()
    names = ["C/2009 F4", "C/2010 U3"]
    data = data[np.isin(data["ObjID"], names)]
    assert len(data) == 2 and np.all(data["A1"] != 0)

    aux = LayupConfigs().auxiliary
    with_ng = _apply_comet(data, _CometArgs(), aux, primary_id_column_name="ObjID")
    grav = data.copy()
    grav["A1"] = grav["A2"] = grav["A3"] = 0.0
    without = _apply_comet(grav, _CometArgs(), aux, primary_id_column_name="ObjID")

    for comet in names:
        ref = expected[expected["ObjID"] == comet][0]
        sigma = float(ref["dinv_ao"])
        d_ng = float(with_ng[with_ng["ObjID"] == comet][0]["inv_ao_CODE"]) - float(ref["inv_ao"])
        d_grav = float(without[without["ObjID"] == comet][0]["inv_ao_CODE"]) - float(ref["inv_ao"])
        assert abs(d_ng) < 0.2 * sigma, f"{comet}: {d_ng:.3f} with non-gravs, sigma {sigma}"
        assert abs(d_grav) > 5.0 * sigma, f"{comet}: gravity only now agrees ({d_grav:.3f})"


def test_apply_comet_partial_gofr_is_an_error(tmpdir):
    "A g(r) law must be given in full or not at all."
    os.chdir(tmpdir)
    data = CSVDataReader(get_test_filepath("code_LPCs.csv"), "csv", primary_id_column_name="ObjID").read_rows()
    data = data[data["ObjID"] == "C/2009 F4"].copy()
    data["r0"] = np.nan
    with pytest.raises(ValueError, match="g\\(r\\) parameters"):
        _apply_comet(data, _CometArgs(), LayupConfigs().auxiliary, primary_id_column_name="ObjID")


def test_apply_comet_never_reaching_reference_is_nan(tmpdir):
    """A comet that turns at aphelion short of 250 au has no original orbit.

    It used to be reported with the elements at its aphelion. q = 1 au and
    e = 0.98 give an aphelion near 99 au.
    """
    os.chdir(tmpdir)
    data = CSVDataReader(get_test_filepath("code_LPCs.csv"), "csv", primary_id_column_name="ObjID").read_rows()
    data = data[:1].copy()
    data["ObjID"] = "TEST Q99"
    data["q"] = 1.0
    data["e"] = 0.98
    data["A1"] = data["A2"] = data["A3"] = 0.0
    out = _apply_comet(data, _CometArgs(), LayupConfigs().auxiliary, primary_id_column_name="ObjID")
    assert np.isnan(out["inv_ao_CODE"][0]) and np.isnan(out["d_ao"][0])
