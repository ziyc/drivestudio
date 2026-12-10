"""Đọc hình học trong file GeoPackage (``.gpkg``) bằng ``sqlite3`` của Python, không cần GDAL.

GeoPackage là cơ sở dữ liệu SQLite; mỗi hình học là một blob gồm header ``GP`` rồi hình học dạng
WKB (chuẩn OGC). Bản đồ nuPlan (``maps/<vùng>/<phiên bản>/map.gpkg``) lưu tâm làn, polygon làn,
biên làn theo cách này.

File này chứa:
- ``parse_geometry``: đổi một blob GeoPackage thành danh sách các đường gấp khúc ``[(x, y), ...]``
  (LineString cho một đường, Polygon cho mỗi vòng, Multi* cho mỗi phần).

Dùng bởi ``drive2sim/ingest/maps/nuplan.py`` khi ingest cảnh nuPlan và lệnh ``d2s scene map``.
Chỉ hỗ trợ LineString, Polygon và Multi* của chúng (đủ cho bản đồ làn), bỏ toạ độ Z và M.
"""

import struct

Point2 = tuple[float, float]

# Kích thước envelope theo 3 bit cờ của header GeoPackage (GeoPackage 1.3, mục 2.1.3.1.1)
_ENVELOPE_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
_WKB_LINESTRING, _WKB_POLYGON, _WKB_MULTILINESTRING, _WKB_MULTIPOLYGON = 2, 3, 5, 6


def parse_geometry(blob: bytes) -> list[list[Point2]]:
    """Đổi một hình học GeoPackage thành các đường gấp khúc 2D.

    Args:
        blob: Giá trị cột hình học (``geom``) đọc từ bảng của GeoPackage.

    Returns:
        Danh sách đường gấp khúc, mỗi đường là danh sách ``(x, y)`` theo đơn vị của hệ toạ độ
        của bảng (với nuPlan là kinh độ, vĩ độ). LineString cho một đường; Polygon cho mỗi vòng
        (vòng ngoài trước); Multi* nối các phần theo thứ tự.

    Raises:
        ValueError: Nếu blob không có header ``GP`` hoặc kiểu WKB chưa hỗ trợ.
    """
    if blob[:2] != b"GP":
        raise ValueError("geometry blob is not a GeoPackage geometry (missing 'GP' magic)")
    flags = blob[3]
    envelope = _ENVELOPE_BYTES.get((flags >> 1) & 0b111)
    if envelope is None:
        raise ValueError(f"unknown GeoPackage envelope indicator in flags {flags:#x}")
    lines, _ = _parse_wkb(blob, 8 + envelope)
    return lines


def _parse_wkb(blob: bytes, offset: int) -> tuple[list[list[Point2]], int]:
    """Đọc một hình học WKB bắt đầu ở ``offset``; trả các đường và vị trí ngay sau hình học.

    Kiểu WKB có thể mang cờ Z/M theo kiểu ISO (cộng 1000, 2000, 3000) hoặc kiểu EWKB (bit cao);
    cả hai đều được nhận, phần Z/M bị bỏ.
    """
    order = "<" if blob[offset] == 1 else ">"
    (code,) = struct.unpack_from(order + "I", blob, offset + 1)
    offset += 5
    iso = code & 0xFFFF
    has_z = bool(code & 0x80000000) or iso // 1000 in (1, 3)
    has_m = bool(code & 0x40000000) or iso // 1000 in (2, 3)
    base = iso % 1000
    dims = 2 + int(has_z) + int(has_m)

    def read_points(at: int) -> tuple[list[Point2], int]:
        (count,) = struct.unpack_from(order + "I", blob, at)
        at += 4
        values = struct.unpack_from(order + "d" * (count * dims), blob, at)
        points = [(values[i * dims], values[i * dims + 1]) for i in range(count)]
        return points, at + 8 * count * dims

    if base == _WKB_LINESTRING:
        points, offset = read_points(offset)
        return [points], offset
    if base == _WKB_POLYGON:
        (rings,) = struct.unpack_from(order + "I", blob, offset)
        offset += 4
        lines = []
        for _ in range(rings):
            ring, offset = read_points(offset)
            lines.append(ring)
        return lines, offset
    if base in (_WKB_MULTILINESTRING, _WKB_MULTIPOLYGON):
        (parts,) = struct.unpack_from(order + "I", blob, offset)
        offset += 4
        lines = []
        for _ in range(parts):
            part, offset = _parse_wkb(blob, offset)
            lines.extend(part)
        return lines, offset
    raise ValueError(f"unsupported WKB geometry type {code}")
