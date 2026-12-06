"""Kiểm tra đọc hình học GeoPackage (WKB) và phép chiếu UTM của phần đọc HD map."""

import struct

import pytest

from drive2sim.ingest.maps.geopackage import parse_geometry
from drive2sim.ingest.maps.projection import lonlat_to_utm, utm_zone_from_epsg


def _gpkg(wkb: bytes, envelope: int = 1) -> bytes:
    """Blob GeoPackage: magic, phiên bản, cờ (little-endian, envelope), srs, envelope, WKB."""
    flags = (envelope << 1) | 1
    sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    return b"GP" + bytes([0, flags]) + struct.pack("<i", 4326) + b"\0" * sizes[envelope] + wkb


def _points(points: list[tuple[float, ...]]) -> bytes:
    return struct.pack("<I", len(points)) + b"".join(
        struct.pack("<" + "d" * len(p), *p) for p in points
    )


def _linestring(points: list[tuple[float, ...]], code: int = 2) -> bytes:
    return b"\x01" + struct.pack("<I", code) + _points(points)


def test_parse_linestring_drops_z_and_skips_envelope() -> None:
    blob = _gpkg(_linestring([(1.0, 2.0, 9.0), (3.0, 4.0, 9.0)], code=1002), envelope=2)
    assert parse_geometry(blob) == [[(1.0, 2.0), (3.0, 4.0)]]


def test_parse_polygon_and_multilinestring() -> None:
    ring = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0)]
    polygon = b"\x01" + struct.pack("<II", 3, 1) + _points(ring)
    assert parse_geometry(_gpkg(polygon)) == [ring]
    multi = b"\x01" + struct.pack("<II", 5, 2)
    multi += _linestring([(0.0, 0.0), (1.0, 1.0)]) + _linestring([(2.0, 2.0), (3.0, 3.0)])
    assert len(parse_geometry(_gpkg(multi, envelope=0))) == 2


def test_parse_rejects_non_geopackage_blob() -> None:
    with pytest.raises(ValueError, match="GP"):
        parse_geometry(b"XX" + b"\0" * 20)


def test_utm_zone_from_epsg() -> None:
    assert utm_zone_from_epsg(32611) == (11, True)
    assert utm_zone_from_epsg(32748) == (48, False)
    with pytest.raises(ValueError):
        utm_zone_from_epsg(4326)


def test_lonlat_to_utm_matches_reference_values() -> None:
    # Trên kinh tuyến trục: easting 500 km; northing = 0,9996 × cung kinh tuyến WGS84
    # (cung tới vĩ độ 45° là 4.984.944,378 m).
    assert lonlat_to_utm(-69.0, 0.0, 19) == pytest.approx((500000.0, 0.0), abs=1e-6)
    easting, northing = lonlat_to_utm(-69.0, 45.0, 19)
    assert easting == pytest.approx(500000.0, abs=1e-6)
    assert northing == pytest.approx(0.9996 * 4984944.378, abs=0.01)
    west, _ = lonlat_to_utm(-70.0, 40.0, 19)
    east, _ = lonlat_to_utm(-68.0, 40.0, 19)
    assert west + east == pytest.approx(1000000.0, abs=1e-6)
    assert lonlat_to_utm(-69.0, -10.0, 19, north=False)[1] < 10000000.0
