import numpy as np
import pytest

from layup.utilities.data_utilities_for_tests import get_test_filepath
from layup.utilities.file_io.Obs80Reader import Obs80DataReader, two_line_rows_match

# A well-formed satellite two-line record (S astrometry line + its lower-case s
# observer-position line) and a second distinct one, plus a normal ground-based
# single-line observation. Column layout matches the real C51/WISE records in
# tests/data/03666.txt.
_SAT1_S = "03666         S2015 08 23.89823 03 55 05.36 +17 52 12.2                L~1WXlC51"
_SAT1_s = "03666         s2015 08 23.89823 1 + 1788.6473 + 6184.6473 + 2386.0656   ~1WXlC51"
_SAT2_S = "03666         S2015 08 24.10000 03 55 10.00 +17 53 00.0                L~1WXlC51"
_SAT2_s = "03666         s2015 08 24.10000 1 + 1700.0000 + 6200.0000 + 2400.0000   ~1WXlC51"
_GROUND = "     DES0024* C2016 10 02.18440 00 35 08.563+01 31 50.69         23.27i      W84"
# A deleted/replaced observation (note 2 code 'x'), a real j4767 WISE/C51 line:
# same exposure as a kept satellite obs but superseded, and carrying no observer
# position of its own.
_DELETED = "j4767K10F61M* x2010 03 26.92800 06 54 29.05 +42 58 36.4                L~0FofC51"


def _write(tmp_path, lines):
    fp = tmp_path / "obs80.txt"
    fp.write_text("\n".join(lines) + "\n")
    return str(fp)


def test_row_count():
    """Test reading in an MPC Obs80 data filer and reading in the correct number of rows."""
    reader = Obs80DataReader(get_test_filepath("03666.txt"))
    row_count = reader.get_row_count()
    # 03666.txt contains one deleted observation (a 1938 photographic plate
    # flagged with note 2 'X'), which is skipped, so the record count is one
    # fewer than the number of astrometry lines.
    assert row_count == 4312

    reader = Obs80DataReader(get_test_filepath("newy6.txt"))
    row_count = reader.get_row_count()
    assert row_count == 6585


@pytest.mark.parametrize("filename", ["03666.txt", "newy6_tiny.txt"])
def test_read_rows(filename):
    """Test reading in a block of rows from an MPC Obs80 data file."""
    # Read in a block of 10 rows from the file.
    reader = Obs80DataReader(get_test_filepath(filename))
    data = reader.read_rows(block_start=0, block_size=10)
    assert len(data) == 10

    overlapping_data = reader.read_rows(block_start=5, block_size=10)
    assert len(overlapping_data) == 10

    # Check that the 5 overlapping rows are the same values
    for i in range(5):
        for col in data.dtype.names:
            val1 = data[col][i + 5]
            val2 = overlapping_data[col][i]

            # For numeric values, special handling for NaN
            if np.issubdtype(data[col].dtype, np.number):
                assert (
                    np.isnan(val1) and np.isnan(val2) or val1 == val2
                ), f"Values don't match for {col}: {val1} != {val2}"
            else:
                # For non-numeric values, regular comparison
                assert val1 == val2, f"Values don't match for {col}: {val1} != {val2}"

    # Read in all rows from the file.
    data = reader.read_rows()
    assert len(data) == reader.get_row_count()


def test_read_objects_with_multiple_ids():
    """Test reading in a group of objects from an MPC Obs80 data file."""
    expected_object_ids = ["DES0028", "DES0007", "DES0075"]

    reader = Obs80DataReader(get_test_filepath("newy6_tiny.txt"), primary_id_column_name="provID")
    full_data = reader.read_rows()

    # Because test file has multiple object than we read in we expect less than the full data.
    data = reader.read_objects(expected_object_ids)
    assert len(data) < len(full_data)
    assert set(data["provID"]) == set(expected_object_ids)

    # Now request all objects in the file.
    all_object_ids = list(set(full_data["provID"]))
    data = reader.read_objects(all_object_ids)
    assert len(data) == len(full_data)


def test_unsupported_pid_raises():
    """Test reading in an MPC Obs80 data file with an unsupported primary ID column."""
    with pytest.raises(ValueError) as e:
        _ = Obs80DataReader(get_test_filepath("03666.txt"), primary_id_column_name="unsupported_id")
        assert (
            e.value.args[0]
            == "The primary_id_column_name 'unsupported_id' is not supported for Obs80DataReader."
        )


def test_read_primary_id_as_str():
    """Test reading in an MPC Obs80 data file with primary ID as string."""
    reader = Obs80DataReader(
        get_test_filepath("newy6_10_row_numeric_ids.txt"), primary_id_column_name="provID"
    )

    data = reader.read_rows()
    assert len(data) == 10
    assert all(isinstance(i, str) for i in data["provID"])
    assert data["provID"][0] == "0000024"


def test_read_obs_pos_units():
    """Test that we read in observatory position units correctly."""
    # Create a reader and read in the lines
    reader = Obs80DataReader(get_test_filepath("03666.txt"))

    # Two lines pulled from 03666.txt
    first_line = "03666         S2015 08 23.89823 03 55 05.36 +17 52 12.2                L~1WXlC51"
    second_line = "03666         s2015 08 23.89823 1 + 1788.6473 + 6184.6473 + 2386.0656   ~1WXlC51"

    data = reader.convert_obs80(first_line, second_line)

    obs_pos_x = 1788.6473
    obs_pos_y = 6184.6473
    obs_pos_z = 2386.0656

    # Check that the observatory position is in km
    assert data[-5] == "ICRF_KM"
    assert data[-4] == 399
    assert data[-3] == pytest.approx(obs_pos_x, rel=1e-5)
    assert data[-2] == pytest.approx(obs_pos_y, rel=1e-5)
    assert data[-1] == pytest.approx(obs_pos_z, rel=1e-5)

    # Now try again with a unit flag of 2. This should read the input as AU which is then converted to km.
    au_second_line = second_line[:32] + "2" + second_line[33:]
    au_data = reader.convert_obs80(first_line, au_second_line)
    assert au_data[-5] == "ICRF_AU"
    assert au_data[-4] == 399
    assert au_data[-3] == pytest.approx(obs_pos_x, rel=1e-5)
    assert au_data[-2] == pytest.approx(obs_pos_y, rel=1e-5)
    assert au_data[-1] == pytest.approx(obs_pos_z, rel=1e-5)

    bad_second_line = second_line[:32] + "3" + second_line[33:]
    with pytest.raises(ValueError):
        reader.convert_obs80(first_line, bad_second_line)


def test_read_roving_observer_position():
    """A roving-observer (V/v) two-line record carries geodetic longitude/latitude
    (deg) and altitude (m) on WGS84 -- not a geocentric satellite position. The
    reader must dispatch on the record type and parse it as such rather than
    mis-reading it as a satellite position (issue #402)."""
    reader = Obs80DataReader(get_test_filepath("03666.txt"))

    first_line = "00433         V2023 08 26.19193220 55 41.10 -08 18 29.6          15.1 VV~7811270"
    second_line = "00433         v2023 08 26.1919321 237.76096  +38.11385      0           ~7811270"

    data = reader.convert_obs80(first_line, second_line)
    assert data[-5] == "WGS84"
    assert data[-4] == 399
    assert data[-3] == pytest.approx(237.76096, rel=1e-6)  # East longitude (deg)
    assert data[-2] == pytest.approx(38.11385, rel=1e-6)  # latitude (deg)
    assert data[-1] == pytest.approx(0.0, abs=1e-9)  # altitude (m)


def test_radar_two_line_record_raises():
    """Radar (R/r) obs80 two-line records are not observer-position lines; the
    reader should raise a clear error rather than mis-parsing them (issue #402)."""
    reader = Obs80DataReader(get_test_filepath("03666.txt"))
    r_first = "00433         R2011 10 23.34124006 53 03.495+46 43 06.69               X~7lwF275"
    r_second = "00433         r2011 10 23.3412401 + 4353.0030 -  481.6100 + 1382.3400   ~7lwF275"
    with pytest.raises(ValueError, match="[Rr]adar"):
        reader.convert_obs80(r_first, r_second)


def test_reader_skips_blank_lines_and_parses_two_line_records():
    """Blank/truncated lines must be skipped, not crash the reader (issue #407),
    and a mixed file of single-line, satellite, and roving records reads cleanly."""
    reader = Obs80DataReader(get_test_filepath("obs80_two_line_records.txt"), primary_id_column_name="provID")
    data = reader.read_rows()
    # single optical + satellite + roving = 3 records; the blank lines are skipped.
    assert len(data) == 3
    assert list(data["sys"]) == ["", "ICRF_KM", "WGS84"]
    # the roving record kept its geodetic position
    roving = data[data["sys"] == "WGS84"][0]
    assert roving["pos1"] == pytest.approx(237.76096, rel=1e-6)
    assert roving["pos3"] == pytest.approx(0.0, abs=1e-9)


def test_clean_satellite_pairs_have_positions(tmp_path):
    """Baseline: two well-formed satellite records parse to two rows, each
    carrying its ICRF_KM observatory position."""
    reader = Obs80DataReader(_write(tmp_path, [_SAT1_S, _SAT1_s, _SAT2_S, _SAT2_s]))
    data = reader.read_rows()
    assert len(data) == 2 == reader.get_row_count()
    assert list(data["sys"]) == ["ICRF_KM", "ICRF_KM"]
    assert not np.isnan(data["pos1"]).any()


def test_duplicate_continuation_line_is_dropped(tmp_path):
    """Regression for the WISE/C51 orphan (Rubin catalog run, object j4767): a
    duplicated ``s`` continuation line must not be emitted as a standalone,
    positionless observation whose position columns get misread as RA/Dec and
    which then falls back to a JPL Horizons lookup. The good pair is kept; the
    stray duplicate is skipped."""
    lines = [_SAT1_S, _SAT1_s, _SAT1_s, _SAT2_S, _SAT2_s]  # note: _SAT1_s appears twice
    reader = Obs80DataReader(_write(tmp_path, lines))
    data = reader.read_rows()
    # Only the two real records survive -- no positionless orphan.
    assert len(data) == 2 == reader.get_row_count()
    assert list(data["sys"]) == ["ICRF_KM", "ICRF_KM"]
    assert not np.isnan(data["pos1"]).any()
    # The orphan would have duplicated _SAT1_s's timestamp; confirm it is gone.
    assert len(set(data["obsTime"])) == 2


def test_leading_orphan_continuation_is_skipped(tmp_path):
    """A continuation line with no preceding first line (e.g. a file sliced in
    the middle of a two-line record) is skipped rather than mis-read."""
    reader = Obs80DataReader(_write(tmp_path, [_SAT1_s, _SAT2_S, _SAT2_s]))
    data = reader.read_rows()
    assert len(data) == 1 == reader.get_row_count()
    assert data["sys"][0] == "ICRF_KM"
    assert not np.isnan(data["pos1"]).any()


def test_first_line_missing_continuation_is_dropped(tmp_path):
    """An S first line whose s continuation is missing must not be paired with
    the next unrelated observation; it is dropped and the following record is
    read on its own."""
    reader = Obs80DataReader(_write(tmp_path, [_SAT1_S, _GROUND, _SAT2_S, _SAT2_s]))
    data = reader.read_rows()
    assert len(data) == 2 == reader.get_row_count()
    # The surviving records: the ground-based single obs (no observer position)
    # and the intact satellite pair.
    assert sorted(data["stn"]) == ["C51", "W84"]
    sat = data[data["stn"] == "C51"][0]
    assert sat["sys"] == "ICRF_KM" and not np.isnan(sat["pos1"])


def test_deleted_observation_is_skipped(tmp_path):
    """A note-2 'x' (deleted/replaced) observation must be skipped entirely, not
    emitted as a positionless record. This is the WISE/C51 orphan that surfaced
    in the full MPC-catalog fit (object j4767): a deleted satellite astrometry
    line has no observer position, so reading it produced a sys='' row that fell
    back to a per-row JPL Horizons lookup."""
    reader = Obs80DataReader(_write(tmp_path, [_SAT1_S, _SAT1_s, _DELETED, _SAT2_S, _SAT2_s]))
    data = reader.read_rows()
    assert len(data) == 2 == reader.get_row_count()
    assert list(data["sys"]) == ["ICRF_KM", "ICRF_KM"]
    assert not np.isnan(data["pos1"]).any()


def test_j4767_wise_excerpt_no_positionless_satellite():
    """Real-data regression: the WISE/C51 block of MPC object j4767 has 12
    satellite S/s pairs and one deleted 'x' line at the same timestamp as a kept
    obs. Every emitted C51 record must carry its ICRF_KM observer position; none
    may be positionless (which is what triggered the Horizons fallback)."""
    reader = Obs80DataReader(get_test_filepath("j4767_wise_excerpt.txt"))
    data = reader.read_rows()
    assert len(data) == 12 == reader.get_row_count()
    assert set(data["stn"]) == {"C51"}
    assert list(data["sys"]) == ["ICRF_KM"] * 12
    assert not np.isnan(data["pos1"]).any()


def test_blank_and_truncated_lines_are_skipped(tmp_path):
    """Blank or truncated lines (shorter than the note-2 column) must be skipped,
    not fed to convert_obs80 where they raise (issue #407)."""
    reader = Obs80DataReader(_write(tmp_path, [_SAT1_S, _SAT1_s, "", "03666  short", _GROUND]))
    data = reader.read_rows()
    assert len(data) == 2 == reader.get_row_count()
    assert sorted(data["stn"]) == ["C51", "W84"]


def test_desync_count_matches_read_and_objects(tmp_path):
    """get_row_count, read_rows and read_objects must all agree on the record
    set even when the file contains a desyncing orphan continuation line."""
    lines = [_SAT1_S, _SAT1_s, _SAT1_s, _GROUND, _SAT2_S, _SAT2_s]
    reader = Obs80DataReader(_write(tmp_path, lines), primary_id_column_name="provID")
    data = reader.read_rows()
    assert reader.get_row_count() == len(data) == 3
    # read_objects over every id present returns exactly the same rows.
    all_ids = list(set(data["provID"]))
    assert len(reader.read_objects(all_ids)) == len(data)


# Two real records whose continuation line does not repeat columns 13-14. The
# MPC repeats only the designation (columns 1-12) on a continuation line: it
# carries neither the discovery asterisk (column 13) nor note 1 (column 14).
# A pairing rule that compared columns 1-14 dropped both lines of every such
# record -- 13,118 observations over 12,731 objects across the numbered and
# unnumbered archives, with zero genuine desyncs among them.
_DISC_SAT_S = "R7020K10EF0O* S2010 03 10.51885 05 36 45.64 +37 12 34.2                L~0JaDC51"
_DISC_SAT_s = "R7020K10EF0O  s2010 03 10.51885 1 + 1932.5539 + 5273.3610 + 4018.4484   ~0JaDC51"
_ROVING_V = "00009        KV2025 06 03.15975 14 45 01.27 -13 37 10.8           9.9 rZ~8vs0247"
_ROVING_v = "00009         v2025 06 03.15975 1 278.4806   +40.8400     303           ~8vs0247"


@pytest.mark.parametrize(
    "first,second",
    [(_DISC_SAT_S, _DISC_SAT_s), (_ROVING_V, _ROVING_v)],
    ids=["discovery_asterisk_col13", "roving_observer_note1_col14"],
)
def test_continuation_line_need_not_repeat_cols_13_14(first, second):
    """Columns 13-14 are outside the designation and are not repeated on a
    continuation line, so they must not take part in the pairing match."""
    assert two_line_rows_match(first, second)


def test_pairing_still_rejects_a_different_designation():
    """The relaxation is confined to columns 13-14: columns 1-12 and the
    observatory code must still agree."""
    other_desig = _DISC_SAT_s.replace("R7020K10EF0O", "R7020K10EF0P", 1)
    assert not two_line_rows_match(_DISC_SAT_S, other_desig)
    other_obscode = _DISC_SAT_s[:77] + "500"
    assert not two_line_rows_match(_DISC_SAT_S, other_obscode)


# A real radar two-line record (275 = Arecibo-era delay/Doppler), the same pair
# used by test_radar_two_line_record_raises above.
_RADAR_R = "00433         R2011 10 23.34124006 53 03.495+46 43 06.69               X~7lwF275"
_RADAR_r = "00433         r2011 10 23.3412401 + 4353.0030 -  481.6100 + 1382.3400   ~7lwF275"


def test_radar_record_is_skipped_not_fatal(tmp_path):
    """A radar record must cost the caller the record, not the file (issue #588).

    Before the fix, convert_obs80 raised on the R/r pair and read_rows()
    propagated it, so a single radar observation anywhere in a file destroyed
    every other observation in it.
    """
    reader = Obs80DataReader(_write(tmp_path, [_SAT1_S, _SAT1_s, _RADAR_R, _RADAR_r, _SAT2_S, _SAT2_s]))
    data = reader.read_rows()

    # The two satellite records survive; only the radar record is lost.
    assert len(data) == 2
    assert list(data["sys"]) == ["ICRF_KM", "ICRF_KM"]
    assert reader.skipped_record_counts == {"unsupported_radar": 1}


def test_row_count_agrees_with_read_rows_when_a_record_is_skipped(tmp_path):
    """get_row_count() must not promise rows that read_rows() will not deliver.

    Both walk _iter_records, so the skip has to happen there rather than at
    conversion time; otherwise block planning would run off the end.
    """
    reader = Obs80DataReader(_write(tmp_path, [_SAT1_S, _SAT1_s, _RADAR_R, _RADAR_r, _GROUND]))
    assert reader.get_row_count() == 2
    assert len(reader.read_rows()) == 2


def test_convert_obs80_still_refuses_radar_directly():
    """The skip is in the record walk; convert_obs80 keeps its guard, so calling
    it with a radar pair directly is still an error rather than silent garbage."""
    reader = Obs80DataReader(get_test_filepath("03666.txt"))
    with pytest.raises(ValueError, match="[Rr]adar"):
        reader.convert_obs80(_RADAR_R, _RADAR_r)


def test_skipped_record_counts_names_every_reason(tmp_path):
    """Each way of losing a record is counted under its own name, so a partial
    loss of input is visible and attributable rather than silent."""
    orphan_s = _SAT2_s  # a continuation line whose first line never appears
    unpaired_S = _SAT1_S  # a first line whose continuation never appears
    reader = Obs80DataReader(
        _write(tmp_path, [_GROUND, _DELETED, _RADAR_R, _RADAR_r, orphan_s, unpaired_S, _GROUND])
    )
    data = reader.read_rows()

    assert len(data) == 2  # the two ground-based observations
    assert reader.skipped_record_counts == {
        "deleted_observation": 1,
        "unsupported_radar": 1,
        "orphan_continuation": 1,
        "first_line_without_continuation": 1,
    }


def test_clean_file_reports_no_skips(tmp_path):
    """A file that loses nothing must report nothing: an empty tally is what
    lets a caller trust a non-empty one."""
    reader = Obs80DataReader(_write(tmp_path, [_SAT1_S, _SAT1_s, _GROUND]))
    assert len(reader.read_rows()) == 2
    assert reader.skipped_record_counts == {}


def test_skips_are_logged_with_a_total(tmp_path, caplog):
    """The tally is also reported through logging, since most callers never look
    at the reader object."""
    reader = Obs80DataReader(_write(tmp_path, [_GROUND, _RADAR_R, _RADAR_r]))
    with caplog.at_level("WARNING"):
        reader.read_rows()
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "radar" in messages
    assert "1 record(s) in this file did not become observations" in messages


def test_skip_counts_describe_the_most_recent_read(tmp_path):
    """The tally is reset per walk, so reading twice does not double it."""
    reader = Obs80DataReader(_write(tmp_path, [_GROUND, _RADAR_R, _RADAR_r]))
    reader.read_rows()
    reader.read_rows()
    assert reader.skipped_record_counts == {"unsupported_radar": 1}


def test_deleted_two_line_record_is_counted_once(tmp_path):
    """A deleted record that had a continuation line must tally once, not twice.

    The continuation is part of the record already counted as deleted; counting
    it again as an orphan would make the tally irreconcilable with the file.
    """
    deleted_S = _SAT1_S[:14] + "x" + _SAT1_S[15:]
    reader = Obs80DataReader(_write(tmp_path, [_GROUND, deleted_S, _SAT1_s, _GROUND]))

    assert len(reader.read_rows()) == 2
    assert reader.skipped_record_counts == {"deleted_observation": 1}


def test_mpctime_to_isotime_pads_seconds():
    """Seconds below 10 keep their leading zero, so the ISO strings sort in time order."""
    from layup.utilities.file_io.Obs80Reader import mpctime_to_isotime

    early = mpctime_to_isotime("2024 01 15.000100")
    later = mpctime_to_isotime("2024 01 15.000200")
    assert early == "2024-01-15T00:00:08.6400"
    assert later == "2024-01-15T00:00:17.2800"
    assert sorted([later, early]) == [early, later]
