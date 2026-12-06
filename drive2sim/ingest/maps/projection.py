"""Chiếu kinh độ, vĩ độ WGS84 sang toạ độ UTM (mét) bằng Python thuần, không cần pyproj.

Bản đồ nuPlan lưu hình học theo kinh độ, vĩ độ (EPSG:4326) còn pose xe trong log theo UTM của
vùng (ví dụ EPSG:32611 cho Las Vegas, ghi trong cột ``epsg`` của bảng ``ego_pose``), nên phải chiếu
bản đồ sang UTM trước khi đặt cạnh quỹ đạo xe.

File này chứa:
- ``utm_zone_from_epsg``: đọc số múi và bán cầu từ mã EPSG UTM WGS84 (326xx bắc, 327xx nam).
- ``lonlat_to_utm``: chiếu một điểm.

Công thức là chuỗi Krüger bậc 3 của phép chiếu Transverse Mercator (Karney 2011, "Transverse
Mercator with an accuracy of a few nanometers", phương trình 9, 35, 36); sai số dưới 1 mm trong
múi. Dùng bởi ``drive2sim/ingest/maps/nuplan.py``.
"""

import math

_WGS84_A = 6378137.0
_WGS84_F = 1 / 298.257223563
_UTM_K0 = 0.9996
_UTM_FALSE_EASTING = 500000.0
_UTM_FALSE_NORTHING_SOUTH = 10000000.0

_N = _WGS84_F / (2 - _WGS84_F)
_A_RECT = _WGS84_A / (1 + _N) * (1 + _N**2 / 4 + _N**4 / 64)
_ALPHA = (
    _N / 2 - 2 * _N**2 / 3 + 5 * _N**3 / 16,
    13 * _N**2 / 48 - 3 * _N**3 / 5,
    61 * _N**3 / 240,
)
_ECCENTRICITY = math.sqrt(_WGS84_F * (2 - _WGS84_F))


def utm_zone_from_epsg(epsg: int) -> tuple[int, bool]:
    """Đọc múi UTM và bán cầu từ mã EPSG của hệ UTM trên WGS84.

    Args:
        epsg: Mã EPSG, ví dụ ``32611`` (múi 11 bắc) hoặc ``32755`` (múi 55 nam).

    Returns:
        ``(số múi, True nếu bán cầu bắc)``.

    Raises:
        ValueError: Nếu mã không thuộc dải 32601–32660 hay 32701–32760.
    """
    zone = epsg % 100
    if epsg // 100 not in (326, 327) or not 1 <= zone <= 60:
        raise ValueError(f"EPSG {epsg} is not a WGS84 UTM zone (326xx or 327xx)")
    return zone, epsg // 100 == 326


def lonlat_to_utm(lon: float, lat: float, zone: int, north: bool = True) -> tuple[float, float]:
    """Chiếu một điểm kinh độ, vĩ độ (độ) sang UTM (easting, northing theo mét) của ``zone``.

    Args:
        lon: Kinh độ (độ, dương về phía đông).
        lat: Vĩ độ (độ, dương về phía bắc).
        zone: Múi UTM 1–60; điểm nằm ngoài múi vẫn chiếu được nhưng sai số tăng dần.
        north: ``True`` cho bán cầu bắc (northing không cộng 10.000 km).

    Returns:
        ``(easting, northing)`` theo mét.
    """
    lon0 = math.radians(-183 + 6 * zone)
    phi, lam = math.radians(lat), math.radians(lon) - lon0
    sin_phi = math.sin(phi)
    t = math.sinh(math.atanh(sin_phi) - _ECCENTRICITY * math.atanh(_ECCENTRICITY * sin_phi))
    xi = math.atan2(t, math.cos(lam))
    eta = math.atanh(math.sin(lam) / math.sqrt(1 + t * t))
    x, y = eta, xi
    for j, alpha in enumerate(_ALPHA, start=1):
        x += alpha * math.cos(2 * j * xi) * math.sinh(2 * j * eta)
        y += alpha * math.sin(2 * j * xi) * math.cosh(2 * j * eta)
    easting = _UTM_FALSE_EASTING + _UTM_K0 * _A_RECT * x
    northing = _UTM_K0 * _A_RECT * y + (0.0 if north else _UTM_FALSE_NORTHING_SOUTH)
    return easting, northing
