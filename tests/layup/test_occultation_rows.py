"""Occultation rows: blank ra/dec are replaced from the occulted star's astrometry."""

import numpy as np

from layup.orbitfit import _is_occultation, _use_star_astrometry

_DTYPE = [(c, "f8") for c in ("ra", "dec", "deltaRA", "deltaDec", "raStar", "decStar")]


def _rows(*rows):
    return np.array(list(rows), dtype=_DTYPE).view(np.recarray)


def test_blank_ra_dec_read_as_nan_is_an_occultation():
    data = _rows(
        (np.nan, np.nan, 0.36, -0.18, 27.734817983, 8.106172251), (10.0, 5.0, np.nan, np.nan, np.nan, np.nan)
    )
    assert _is_occultation(data[0])
    assert not _is_occultation(data[1])


def test_row_without_star_columns_is_not_an_occultation():
    data = np.array([(np.nan, np.nan)], dtype=[("ra", "f8"), ("dec", "f8")]).view(np.recarray)
    assert not _is_occultation(data[0])


def test_star_astrometry_fills_ra_dec_in_place():
    data = _rows((np.nan, np.nan, 0.36, -0.18, 27.734817983, 8.106172251))
    for d in data:
        if _is_occultation(d):
            _use_star_astrometry(d)
    dec_star = 8.106172251
    assert data["ra"][0] == np.float64(27.734817983 + (0.36 / 3600) / np.cos(np.radians(dec_star)))
    assert data["dec"][0] == np.float64(dec_star - 0.18 / 3600)


def test_blank_offset_is_taken_as_zero():
    data = _rows((np.nan, np.nan, np.nan, -0.18, 27.734817983, 8.106172251))
    assert _is_occultation(data[0])
    _use_star_astrometry(data[0])
    assert data["ra"][0] == np.float64(27.734817983)
    assert np.isfinite(data["dec"][0])
