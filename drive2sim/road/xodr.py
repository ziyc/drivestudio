"""Ghi và kiểm OpenDRIVE (``map.xodr``) từ lớp đường ``RoadFile``, thuần Python.

File này chứa:
- ``Geometry``: một phần tử ``geometry`` của planView (``line`` hoặc ``paramPoly3`` chuẩn hoá).
- ``fit_plan_view``: dựng planView qua các trạm của đường tham chiếu: mỗi đoạn giữa hai trạm là
  một đường cong Hermite bậc ba (``paramPoly3``, ``pRange="normalized"``) đi đúng hai điểm và đúng
  hướng tiếp tuyến ở hai đầu, nên đường liền và hướng liên tục; đoạn thẳng ghi ``line``.
- ``geometry_point``: điểm và hướng tại tham số ``p`` của một geometry (line, arc, paramPoly3).
- ``build_xodr``: OpenDRIVE 1.4 của một ``RoadFile``: một road, planView, elevationProfile,
  ``laneOffset`` và một laneSection có làn trái, phải (bề rộng hằng).
- ``validate_xodr``: đọc lại XML và kiểm cấu trúc (header 1.4+, độ dài road bằng tổng geometry,
  ``s`` liên tục, điểm cuối geometry trùng điểm đầu geometry sau, id làn liền, bề rộng dương).
- ``planview_error``: sai lệch lớn nhất giữa planView và các trạm tham chiếu.

Không cần numpy: CLI, Studio và ``carla_scene`` dùng được trong mọi môi trường. Xem
docs/drive2sim/ROAD_DATA.md.
"""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional
from xml.sax.saxutils import escape

from drive2sim.core.schema import RoadFile, RoadLane, RoadStation, RoadValidation

# Hai geometry liền nhau được coi là nối liền khi điểm cuối và điểm đầu cách nhau dưới mức này.
MAX_GAP_M = 0.01
_INTEGRATION_STEPS = 64


@dataclass(frozen=True)
class Geometry:
    """Một phần tử ``geometry`` của planView.

    Attributes:
        s: Vị trí bắt đầu dọc road (m).
        x: Toạ độ x điểm đầu.
        y: Toạ độ y điểm đầu.
        hdg: Hướng ở điểm đầu (rad).
        length: Độ dài cung (m).
        poly: Hệ số ``(aU, bU, cU, dU, aV, bV, cV, dV)`` của ``paramPoly3`` chuẩn hoá theo
            ``p`` trong ``[0, 1]``; ``None`` là ``line``.
    """

    s: float
    x: float
    y: float
    hdg: float
    length: float
    poly: Optional[tuple[float, ...]] = None


def _wrap(angle: float) -> float:
    """Đưa góc về ``(-pi, pi]``."""
    return math.atan2(math.sin(angle), math.cos(angle))


def _poly_point(poly: tuple[float, ...], p: float) -> tuple[float, float, float, float]:
    """``(u, v, du/dp, dv/dp)`` của đường cong ``paramPoly3`` tại ``p``."""
    au, bu, cu, du, av, bv, cv, dv = poly
    u = au + bu * p + cu * p * p + du * p**3
    v = av + bv * p + cv * p * p + dv * p**3
    return u, v, bu + 2 * cu * p + 3 * du * p * p, bv + 2 * cv * p + 3 * dv * p * p


def _poly_length(poly: tuple[float, ...]) -> float:
    """Độ dài cung của ``paramPoly3`` trên ``[0, 1]`` (Simpson)."""
    n = _INTEGRATION_STEPS
    total = 0.0
    for i in range(n + 1):
        _, _, du, dv = _poly_point(poly, i / n)
        weight = 1 if i in (0, n) else (4 if i % 2 else 2)
        total += weight * math.hypot(du, dv)
    return total / (3 * n)


def fit_plan_view(stations: list[tuple[float, float, float]]) -> list[Geometry]:
    """PlanView qua các điểm ``(x, y, heading)`` của đường tham chiếu.

    Args:
        stations: Các trạm theo thứ tự đi, ít nhất hai trạm, hai trạm liền nhau không trùng.

    Returns:
        Các geometry nối liền, ``s`` cộng dồn từ độ dài cung thực.

    Raises:
        ValueError: Có ít hơn hai trạm hoặc hai trạm trùng nhau.
    """
    if len(stations) < 2:
        raise ValueError("cần ít nhất hai trạm để dựng planView")
    geometries: list[Geometry] = []
    s = 0.0
    for (x0, y0, h0), (x1, y1, h1) in zip(stations, stations[1:]):
        dx, dy = x1 - x0, y1 - y0
        chord = math.hypot(dx, dy)
        if chord < 1e-6:
            raise ValueError("hai trạm liền nhau trùng nhau")
        cos0, sin0 = math.cos(h0), math.sin(h0)
        ul, vl = cos0 * dx + sin0 * dy, -sin0 * dx + cos0 * dy
        dh = _wrap(h1 - h0)
        if abs(dh) < 1e-5 and abs(vl) < 1e-4:
            geometries.append(Geometry(s, x0, y0, math.atan2(dy, dx), chord))
            s += chord
            continue
        # Hermite bậc ba trong hệ cục bộ của điểm đầu: P0 = 0, P1 = (ul, vl),
        # tiếp tuyến đầu (chord, 0), tiếp tuyến cuối chord * (cos dh, sin dh).
        t0u, t0v = chord, 0.0
        t1u, t1v = chord * math.cos(dh), chord * math.sin(dh)
        poly = (
            0.0,
            t0u,
            3 * ul - 2 * t0u - t1u,
            -2 * ul + t0u + t1u,
            0.0,
            t0v,
            3 * vl - 2 * t0v - t1v,
            -2 * vl + t0v + t1v,
        )
        length = _poly_length(poly)
        geometries.append(Geometry(s, x0, y0, h0, length, poly))
        s += length
    return geometries


def geometry_point(
    kind: str, x: float, y: float, hdg: float, length: float, attrs: dict[str, float], p: float
) -> tuple[float, float, float]:
    """Điểm ``(x, y, hướng)`` tại phần ``p`` (0–1) của một geometry OpenDRIVE.

    Args:
        kind: ``line``, ``arc`` hoặc ``paramPoly3``.
        x: Toạ độ x điểm đầu.
        y: Toạ độ y điểm đầu.
        hdg: Hướng điểm đầu.
        length: Độ dài geometry.
        attrs: Thuộc tính của phần tử con (``curvature`` của arc; ``aU``…``dV`` và ``pRange``
            dạng số ``1.0`` = normalized, ``0.0`` = arcLength của paramPoly3).
        p: Phần độ dài đã đi, 0–1.

    Returns:
        ``(x, y, hướng)``.

    Raises:
        ValueError: Loại geometry chưa hỗ trợ.
    """
    if kind == "line":
        d = p * length
        return x + d * math.cos(hdg), y + d * math.sin(hdg), hdg
    if kind == "arc":
        k = attrs["curvature"]
        d = p * length
        if abs(k) < 1e-12:
            return x + d * math.cos(hdg), y + d * math.sin(hdg), hdg
        h = hdg + k * d
        return x + (math.sin(h) - math.sin(hdg)) / k, y - (math.cos(h) - math.cos(hdg)) / k, h
    if kind == "paramPoly3":
        poly = tuple(attrs[k] for k in ("aU", "bU", "cU", "dU", "aV", "bV", "cV", "dV"))
        t = p if attrs.get("pRange", 1.0) else p * length
        u, v, du, dv = _poly_point(poly, t)
        c, s = math.cos(hdg), math.sin(hdg)
        return x + c * u - s * v, y + s * u + c * v, hdg + math.atan2(dv, du)
    raise ValueError(f"unsupported geometry {kind}")


def _lane_xml(lane: RoadLane) -> str:
    mark = "none"  # Chưa nhận dạng vạch kẻ; không bịa vạch trong bản đồ xuất.
    return (
        f'          <lane id="{lane.id}" type="{lane.kind}" level="false"><link/>'
        f'<width sOffset="0" a="{lane.width:.4f}" b="0" c="0" d="0"/>'
        f'<roadMark sOffset="0" type="{mark}" weight="standard" color="standard" width="0.12"/>'
        "</lane>"
    )


def build_xodr(road: RoadFile) -> str:
    """OpenDRIVE 1.4 của một ``RoadFile`` (một road, một laneSection).

    Args:
        road: Lớp đường; ``reference_line`` có ít nhất hai trạm.

    Returns:
        Nội dung ``map.xodr``.
    """
    stations = road.reference_line
    geometries = fit_plan_view([(st.x, st.y, st.heading) for st in stations])
    total = geometries[-1].s + geometries[-1].length
    plan, elevation = [], []
    for geom, st0, st1 in zip(geometries, stations, stations[1:]):
        head = (
            f'      <geometry s="{geom.s:.4f}" x="{geom.x:.4f}" y="{geom.y:.4f}" '
            f'hdg="{geom.hdg:.6f}" length="{geom.length:.4f}">'
        )
        if geom.poly is None:
            plan.append(head + "<line/></geometry>")
        else:
            names = ("aU", "bU", "cU", "dU", "aV", "bV", "cV", "dV")
            coeffs = " ".join(f'{n}="{v:.8g}"' for n, v in zip(names, geom.poly))
            plan.append(head + f'<paramPoly3 {coeffs} pRange="normalized"/></geometry>')
        slope = (st1.z - st0.z) / geom.length
        elevation.append(
            f'      <elevation s="{geom.s:.4f}" a="{st0.z:.4f}" b="{slope:.6f}" c="0" d="0"/>'
        )
    left = sorted((lane for lane in road.lanes if lane.id > 0), key=lambda la: -la.id)
    right = sorted((lane for lane in road.lanes if lane.id < 0), key=lambda la: -la.id)
    name = escape(road.scene_id)
    lines = [
        '<?xml version="1.0" standalone="yes"?>',
        "<OpenDRIVE>",
        f'  <header revMajor="1" revMinor="4" name="{name}" version="1.0" vendor="drive2sim"/>',
        f'  <road name="{name}" length="{total:.4f}" id="1" junction="-1">',
        "    <link/>",
        '    <type s="0" type="town"><speed max="50" unit="km/h"/></type>',
        "    <planView>",
        *plan,
        "    </planView>",
        "    <elevationProfile>",
        *elevation,
        "    </elevationProfile>",
        "    <lateralProfile/>",
        "    <lanes>",
        f'      <laneOffset s="0" a="{road.lane_offset:.4f}" b="0" c="0" d="0"/>',
        '      <laneSection s="0">',
    ]
    if left:
        lines += ["        <left>", *[_lane_xml(lane) for lane in left], "        </left>"]
    lines += [
        '        <center><lane id="0" type="none" level="false"><link/><roadMark sOffset="0" '
        'type="none" weight="standard" color="standard" width="0.12"/></lane></center>'
    ]
    if right:
        lines += ["        <right>", *[_lane_xml(lane) for lane in right], "        </right>"]
    lines += ["      </laneSection>", "    </lanes>", "  </road>", "</OpenDRIVE>", ""]
    return "\n".join(lines)


def _floats(element: ET.Element, names: tuple[str, ...]) -> dict[str, float]:
    return {name: float(element.attrib[name]) for name in names}


def validate_xodr(text: str) -> RoadValidation:
    """Đọc lại ``map.xodr`` và kiểm cấu trúc.

    Kiểm: gốc ``OpenDRIVE``, header ``revMajor=1``, ``revMinor>=4``; mỗi road có planView,
    ``s`` của geometry bắt đầu từ 0 và liền nhau, độ dài road bằng tổng độ dài geometry (sai
    dưới 1 cm), điểm cuối mỗi geometry trùng điểm đầu geometry sau (dưới ``MAX_GAP_M``); mỗi
    laneSection có làn tâm id 0, làn trái id 1..n, làn phải -1..-m liền nhau, bề rộng dương;
    elevation có ``s`` tăng dần.

    Args:
        text: Nội dung file.

    Returns:
        ``RoadValidation``.
    """
    errors: list[str] = []
    count, max_gap = 0, 0.0
    try:
        root = ET.fromstring(text)
    except ET.ParseError as error:
        return RoadValidation(valid=False, errors=[f"xml parse error: {error}"])
    if root.tag != "OpenDRIVE":
        errors.append(f"root is {root.tag}, expected OpenDRIVE")
    header = root.find("header")
    if header is None:
        errors.append("missing header")
    elif header.get("revMajor") != "1" or int(header.get("revMinor", "0")) < 4:
        errors.append("header must be OpenDRIVE 1.4 or newer")
    roads = root.findall("road")
    if not roads:
        errors.append("no road")
    for road in roads:
        rid = road.get("id")
        geoms = road.findall("planView/geometry")
        if not geoms:
            errors.append(f"road {rid}: empty planView")
            continue
        expected_s, end = 0.0, None
        for geom in geoms:
            count += 1
            g = _floats(geom, ("s", "x", "y", "hdg", "length"))
            if g["length"] <= 0:
                errors.append(f"road {rid}: geometry at s={g['s']} has length <= 0")
            if abs(g["s"] - expected_s) > MAX_GAP_M:
                errors.append(f"road {rid}: geometry s={g['s']:.3f}, expected {expected_s:.3f}")
            if end is not None:
                gap = math.hypot(g["x"] - end[0], g["y"] - end[1])
                max_gap = max(max_gap, gap)
                if gap > MAX_GAP_M:
                    errors.append(f"road {rid}: gap {gap:.3f} m before geometry s={g['s']:.3f}")
            child = next(iter(geom), None)
            if child is None:
                errors.append(f"road {rid}: geometry without shape")
                break
            attrs: dict[str, float] = {}
            if child.tag == "arc":
                attrs = _floats(child, ("curvature",))
            elif child.tag == "paramPoly3":
                attrs = _floats(child, ("aU", "bU", "cU", "dU", "aV", "bV", "cV", "dV"))
                attrs["pRange"] = 0.0 if child.get("pRange") == "arcLength" else 1.0
            elif child.tag != "line":
                errors.append(f"road {rid}: unsupported geometry {child.tag}")
                break
            end = geometry_point(child.tag, g["x"], g["y"], g["hdg"], g["length"], attrs, 1.0)
            expected_s = g["s"] + g["length"]
        if abs(float(road.get("length", "0")) - expected_s) > MAX_GAP_M:
            errors.append(f"road {rid}: length {road.get('length')} != sum {expected_s:.4f}")
        last_s = -1.0
        for elev in road.findall("elevationProfile/elevation"):
            s = float(elev.get("s", "0"))
            if s <= last_s:
                errors.append(f"road {rid}: elevation s not increasing at {s}")
            last_s = s
        sections = road.findall("lanes/laneSection")
        if not sections:
            errors.append(f"road {rid}: no laneSection")
        for section in sections:
            if section.find("center/lane[@id='0']") is None:
                errors.append(f"road {rid}: laneSection without center lane 0")
            for side, sign in (("left", 1), ("right", -1)):
                ids = sorted(
                    abs(int(lane.get("id", "0"))) for lane in section.findall(f"{side}/lane")
                )
                if ids != list(range(1, len(ids) + 1)):
                    errors.append(f"road {rid}: {side} lane ids {ids} not contiguous from 1")
                for lane in section.findall(f"{side}/lane"):
                    if int(lane.get("id", "0")) * sign <= 0:
                        errors.append(f"road {rid}: lane {lane.get('id')} on wrong side")
                    width = lane.find("width")
                    if width is None or float(width.get("a", "0")) <= 0:
                        errors.append(f"road {rid}: lane {lane.get('id')} width <= 0")
    return RoadValidation(
        valid=not errors, errors=errors, geometries=count, max_gap_m=round(max_gap, 6)
    )


def planview_error(stations: list[RoadStation], samples: int = 8) -> float:
    """Sai lệch lớn nhất (m) giữa planView dựng từ ``stations`` và đường gấp khúc qua các trạm.

    Lấy mẫu mỗi geometry ``samples`` điểm, đo khoảng cách tới đoạn thẳng nối hai trạm của nó.
    """
    geoms = fit_plan_view([(st.x, st.y, st.heading) for st in stations])
    worst = 0.0
    for geom, a, b in zip(geoms, stations, stations[1:]):
        attrs: dict[str, float] = {}
        kind = "line"
        if geom.poly is not None:
            kind = "paramPoly3"
            names = ("aU", "bU", "cU", "dU", "aV", "bV", "cV", "dV")
            attrs = {**dict(zip(names, geom.poly)), "pRange": 1.0}
        ax, ay, bx, by = a.x, a.y, b.x, b.y
        seg = math.hypot(bx - ax, by - ay)
        for i in range(samples + 1):
            px, py, _ = geometry_point(
                kind, geom.x, geom.y, geom.hdg, geom.length, attrs, i / samples
            )
            t = max(0.0, min(1.0, ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / (seg * seg)))
            worst = max(worst, math.hypot(px - (ax + t * (bx - ax)), py - (ay + t * (by - ay))))
    return worst
