"""Dựng ``map.xodr`` (OpenDRIVE 1.4) cho CARLA từ bản đồ làn (``map_lanes.json`` của gói).

CARLA dựng mesh mặt đường, waypoint và đường đi cho Traffic Manager từ ``map.xodr`` của
``scene.usdz`` (``client.generate_opendrive_world``). Khi cảnh có HD map (CONTRACTS mục 2.3), file
này thay con đường một làn bám quỹ đạo (``carla_scene.opendrive``) bằng mạng làn thật:

- Các làn cùng ``group`` (đi cùng chiều cạnh nhau) thành **một road nhiều làn**: đường tham chiếu
  là tâm làn ngoài cùng bên trái, mọi làn là làn phải (``-1``, ``-2``, ...) để xe chạy theo chiều
  tăng của ``s``; bề rộng từng làn đo dọc đường từ khoảng cách giữa các tâm làn (biên chung nằm
  giữa hai tâm), nên làn hẹp lại, rộng ra, tách nhập đều khớp với bản đồ. Gộp như vậy để Traffic
  Manager đổi làn được: CARLA chỉ đổi làn trong cùng một road. Làn bên trong vạch đứt, mép vạch
  liền.
- Mỗi đoạn nối (``connectors``) là một road một làn thuộc một junction. Junction gom các đoạn nối
  cùng ngã tư, cùng road đi ra hoặc cùng road đi vào, để mỗi road có đúng một junction phía trước
  và một phía sau như OpenDRIVE yêu cầu.
- Độ cao lấy theo điểm gần nhất của mặt đường dọc quỹ đạo (bản đồ chỉ có 2D).

Làn giữa (``lane id="0"``) luôn có ``roadMark``: thiếu nó, CARLA 1.0 treo khi dựng mesh (client
chờ mãi, ``carla.Map`` phía client vẫn đọc được), đo 04/12/2026.

File này chứa:
- ``resample``: lấy mẫu lại đường gấp khúc cách đều.
- ``road_map_opendrive``: hàm chính, trả nội dung ``map.xodr`` và thống kê.

Dùng bởi ``carla_scene.write_usdz`` khi gói có ``map_lanes.json``. Chỉ cần numpy (chạy trong
Python của CARLA).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional
from xml.sax.saxutils import escape

import numpy as np

STEP_M = 2.0
MIN_LANE_WIDTH_M = 0.5
# Đoạn nối và nhóm làn đánh số riêng; junction đánh từ số này để không trùng id road
JUNCTION_ID_BASE = 100000


def _mark(kind: str) -> str:
    """``roadMark`` trắng chuẩn kiểu ``kind`` (``solid``, ``broken``, ``none``)."""
    return f'<roadMark sOffset="0" type="{kind}" weight="standard" color="standard" width="0.12"/>'


def resample(points: np.ndarray, step: float = STEP_M) -> np.ndarray:
    """Lấy mẫu lại đường gấp khúc 2D cách đều khoảng ``step`` mét, giữ hai đầu.

    Tâm làn của bản đồ thường dày (nuPlan khoảng 0,5 m một điểm); số đoạn thẳng trong
    ``map.xodr`` tỉ lệ với số điểm nên lấy thưa lại.

    Args:
        points: Mảng ``(N, 2)``.
        step: Khoảng cách mong muốn (m).

    Returns:
        Mảng ``(M, 2)`` với ``M >= 2``, hoặc mảng rỗng ``(0, 2)`` nếu đường dài dưới 5 cm.
    """
    points = np.asarray(points, dtype=np.float64)[:, :2]
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate([[True], segment > 1e-3])
    points = points[keep]
    if len(points) < 2:
        return np.zeros((0, 2))
    distance = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    if distance[-1] < 0.05:
        return np.zeros((0, 2))
    count = max(2, int(round(distance[-1] / step)) + 1)
    targets = np.linspace(0.0, distance[-1], count)
    return np.stack([np.interp(targets, distance, points[:, k]) for k in range(2)], axis=1)


def _left_normals(reference: np.ndarray) -> np.ndarray:
    """Pháp tuyến đơn vị hướng sang trái tại từng điểm của đường tham chiếu."""
    tangent = np.gradient(reference, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    return np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)


def _lateral_offsets(reference: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Khoảng lệch ngang có dấu (trái dương) của ``line`` tại từng điểm của ``reference``.

    Lấy điểm gần nhất trên ``line``; ở chỗ điểm gần nhất là một đầu mút (``line`` ngắn hơn
    ``reference``) thì trả NaN để nơi gọi điền bằng giá trị gần đó.
    """
    start, end = line[:-1], line[1:]
    direction = end - start
    length2 = np.maximum((direction**2).sum(axis=1), 1e-12)
    relative = reference[:, None, :] - start[None, :, :]
    t = np.clip((relative * direction[None]).sum(axis=2) / length2[None], 0.0, 1.0)
    nearest = start[None] + t[..., None] * direction[None]
    distance = np.linalg.norm(nearest - reference[:, None, :], axis=2)
    best = distance.argmin(axis=1)
    rows = np.arange(len(reference))
    point = nearest[rows, best]
    offset = ((point - reference) * _left_normals(reference)).sum(axis=1)
    at_end = ((best == 0) & (t[rows, best] <= 0.0)) | (
        (best == len(start) - 1) & (t[rows, best] >= 1.0)
    )
    offset[at_end] = np.nan
    return offset


def _fill(values: np.ndarray, default: float) -> np.ndarray:
    """Điền NaN bằng giá trị hợp lệ gần nhất theo chỉ số (không có thì ``default``)."""
    valid = np.flatnonzero(~np.isnan(values))
    if len(valid) == 0:
        return np.full_like(values, default)
    index = np.arange(len(values))
    return np.interp(index, valid, values[valid])


@dataclass
class _Road:
    """Một road của ``map.xodr`` đang dựng.

    Attributes:
        road_id: Số hiệu road.
        name: Tên (``group_<id>`` hoặc ``connector_<id>``).
        reference: Đường tham chiếu ``(N, 2)``.
        widths: Bề rộng từng làn phải tại từng điểm, ``(số làn, N)``.
        lane_keys: ``id`` làn của bản đồ theo thứ tự làn ``-1``, ``-2``, ...
        junction: Junction chứa road (đoạn nối), ``-1`` nếu không.
        predecessor: ``(loại, id, điểm nối)`` của phần tử phía trước, ``None`` nếu không có.
        successor: Như ``predecessor`` cho phía sau.
        lane_links: Với đoạn nối: ``(số làn ở road trước, số làn ở road sau)``.
    """

    road_id: int
    name: str
    reference: np.ndarray
    widths: np.ndarray
    lane_keys: list[str]
    junction: int = -1
    predecessor: Optional[tuple[str, int, str]] = None
    successor: Optional[tuple[str, int, str]] = None
    lane_links: tuple[Optional[int], Optional[int]] = (None, None)


def _group_geometry(lanes: list[dict]) -> Optional[tuple[np.ndarray, np.ndarray, list[str]]]:
    """Đường tham chiếu, bề rộng từng làn dọc đường và thứ tự làn (trái → phải) của một nhóm.

    Returns:
        ``(reference, widths, lane_ids)`` hoặc ``None`` khi tâm làn của nhóm quá ngắn.
    """
    lines = {lane["id"]: resample(np.asarray(lane["centerline"])) for lane in lanes}
    lines = {key: line for key, line in lines.items() if len(line) >= 2}
    if not lines:
        return None
    width_of = {lane["id"]: float(lane["width"]) for lane in lanes}
    first_key = next(iter(lines))
    side = {first_key: 0.0}
    for key, line in lines.items():
        if key != first_key:
            offsets = _lateral_offsets(lines[first_key], line)
            side[key] = 0.0 if np.isnan(offsets).all() else float(np.nanmedian(offsets))
    order = sorted(lines, key=lambda key: -side[key])
    reference = lines[order[0]]
    offsets = [np.zeros(len(reference))]
    for key in order[1:]:
        raw = _lateral_offsets(reference, lines[key])
        offsets.append(_fill(raw, offsets[-1].mean() - width_of[key]))
    # biên: mép trái, giữa hai tâm liền nhau, mép phải
    boundaries = [offsets[0] + width_of[order[0]] / 2]
    for left, right in zip(offsets[:-1], offsets[1:]):
        boundaries.append((left + right) / 2)
    boundaries.append(offsets[-1] - width_of[order[-1]] / 2)
    widths = np.stack([boundaries[j] - boundaries[j + 1] for j in range(len(order))])
    return reference, np.maximum(widths, MIN_LANE_WIDTH_M), order


def _road_xml(road: _Road, ground_z: Callable[[np.ndarray], np.ndarray]) -> str:
    """XML của một road: đường tham chiếu, độ cao, các làn phải có bề rộng tuyến tính từng đoạn."""
    points = road.reference
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    heading = np.arctan2(np.diff(points[:, 1]), np.diff(points[:, 0]))
    s = np.concatenate([[0.0], np.cumsum(segment)])
    z = ground_z(points)
    geometry, elevation = [], []
    for i, length in enumerate(segment):
        geometry.append(
            f'      <geometry s="{s[i]:.4f}" x="{points[i, 0]:.4f}" y="{points[i, 1]:.4f}" '
            f'hdg="{heading[i]:.6f}" length="{length:.4f}"><line/></geometry>'
        )
        elevation.append(
            f'      <elevation s="{s[i]:.4f}" a="{z[i]:.4f}" '
            f'b="{(z[i + 1] - z[i]) / length:.6f}" c="0" d="0"/>'
        )
    # đường tham chiếu là tâm làn -1: dời sang trái nửa bề rộng của làn đó
    lane_offset = [
        f'      <laneOffset s="{s[i]:.4f}" a="{road.widths[0, i] / 2:.4f}" '
        f'b="{(road.widths[0, i + 1] - road.widths[0, i]) / 2 / length:.6f}" c="0" d="0"/>'
        for i, length in enumerate(segment)
    ]
    link = []
    for tag, target in (("predecessor", road.predecessor), ("successor", road.successor)):
        if target is None:
            continue
        kind, element, contact = target
        if kind == "junction":
            link.append(f'<{tag} elementType="junction" elementId="{element}"/>')
        else:
            link.append(
                f'<{tag} elementType="road" elementId="{element}" contactPoint="{contact}"/>'
            )
    lanes_xml = []
    count = len(road.lane_keys)
    for j in range(count):
        lane_link = ""
        if road.junction >= 0:
            before, after = road.lane_links
            lane_link = "".join(
                f'<{tag} id="{value}"/>'
                for tag, value in (("predecessor", before), ("successor", after))
                if value is not None
            )
        widths = "".join(
            f'<width sOffset="{s[i]:.4f}" a="{road.widths[j, i]:.4f}" '
            f'b="{(road.widths[j, i + 1] - road.widths[j, i]) / length:.6f}" c="0" d="0"/>'
            for i, length in enumerate(segment)
        )
        mark = _mark("solid" if j == count - 1 else "broken")
        lanes_xml.append(
            f'          <lane id="{-(j + 1)}" type="driving" level="false">'
            f"<link>{lane_link}</link>{widths}{mark}</lane>"
        )
    return "\n".join(
        [
            f'  <road name="{escape(road.name)}" length="{s[-1]:.4f}" id="{road.road_id}" '
            f'junction="{road.junction}">',
            f"    <link>{''.join(link)}</link>",
            '    <type s="0" type="town"><speed max="50" unit="km/h"/></type>',
            "    <planView>",
            *geometry,
            "    </planView>",
            "    <elevationProfile>",
            *elevation,
            "    </elevationProfile>",
            "    <lateralProfile/>",
            "    <lanes>",
            *lane_offset,
            '      <laneSection s="0">',
            # roadMark của làn giữa là bắt buộc với CARLA 1.0 (xem docstring của file)
            f'        <center><lane id="0" type="none" level="false"><link/>{_mark("solid")}'
            "</lane></center>",
            "        <right>",
            *lanes_xml,
            "        </right>",
            "      </laneSection>",
            "    </lanes>",
            "  </road>",
        ]
    )


def _ground_lookup(ground: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Hàm trả độ cao mặt đường tại điểm gần nhất của ``ground`` (``(M, 3)``) cho từng điểm."""
    ground = np.asarray(ground, dtype=np.float64)

    def ground_z(points: np.ndarray) -> np.ndarray:
        distance = ((points[:, None, :] - ground[None, :, :2]) ** 2).sum(axis=2)
        return ground[distance.argmin(axis=1), 2]

    return ground_z


def road_map_opendrive(road_map: dict, ground: np.ndarray, name: str) -> tuple[str, dict]:
    """Dựng ``map.xodr`` từ bản đồ làn ở hệ world của run.

    Args:
        road_map: Nội dung ``map_lanes.json`` (schema ``RoadMap``, ``frame`` là ``world``).
        ground: Điểm mặt đường dọc quỹ đạo ``(M, 3)`` (gốc rig đã hạ xuống mặt đường), để lấy
            độ cao cho bản đồ 2D.
        name: Tên bản đồ ghi vào header.

    Returns:
        ``(nội dung map.xodr, thống kê)``; thống kê gồm số road, số làn, số đoạn nối, số junction,
        số road nhiều làn.

    Raises:
        ValueError: Nếu bản đồ không có làn nào dựng được.
    """
    ground_z = _ground_lookup(ground)
    groups: dict[str, list[dict]] = {}
    for lane in road_map.get("lanes", []):
        groups.setdefault(lane.get("group") or f"lane:{lane['id']}", []).append(lane)
    roads: list[_Road] = []
    lane_place: dict[str, tuple[int, int]] = {}  # id làn -> (road, số làn trong road)
    for key, lanes in groups.items():
        built = _group_geometry(lanes)
        if built is None:
            continue
        reference, widths, order = built
        road = _Road(len(roads) + 1, f"group_{key}", reference, widths, order)
        roads.append(road)
        for j, lane_id in enumerate(order):
            lane_place[lane_id] = (road.road_id, -(j + 1))
    if not roads:
        raise ValueError("bản đồ không có làn nào đủ dài để dựng map.xodr")

    connectors = [
        c
        for c in road_map.get("connectors", [])
        if c["from_lane"] in lane_place or c["to_lane"] in lane_place
    ]
    # gom đoạn nối thành junction: cùng ngã tư, cùng road đi ra, hoặc cùng road đi vào
    parent: dict[tuple, tuple] = {}

    def find(item: tuple) -> tuple:
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for connector in connectors:
        node = ("connector", connector["id"])
        keys = []
        if connector["from_lane"] in lane_place:
            keys.append(("out", lane_place[connector["from_lane"]][0]))
        if connector["to_lane"] in lane_place:
            keys.append(("in", lane_place[connector["to_lane"]][0]))
        if connector.get("intersection"):
            keys.append(("intersection", connector["intersection"]))
        for item in keys:
            parent[find(node)] = find(item)
    junction_ids: dict[tuple, int] = {}
    junction_of: dict[str, int] = {}
    for connector in connectors:
        root = find(("connector", connector["id"]))
        junction_ids.setdefault(root, JUNCTION_ID_BASE + len(junction_ids))
        junction_of[connector["id"]] = junction_ids[root]

    by_id = {road.road_id: road for road in roads}
    junction_connections: dict[int, list[tuple[int, int, int]]] = {}
    for connector in connectors:
        line = resample(np.asarray(connector["centerline"]))
        if len(line) < 2:
            continue
        junction = junction_of[connector["id"]]
        road = _Road(
            len(roads) + 1,
            f"connector_{connector['id']}",
            line,
            np.full((1, len(line)), float(connector["width"])),
            [connector["id"]],
            junction=junction,
        )
        source = lane_place.get(connector["from_lane"])
        target = lane_place.get(connector["to_lane"])
        if source is not None:
            road.predecessor = ("road", source[0], "end")
            by_id[source[0]].successor = ("junction", junction, "")
            junction_connections.setdefault(junction, []).append(
                (source[0], road.road_id, source[1])
            )
        if target is not None:
            road.successor = ("road", target[0], "start")
            by_id[target[0]].predecessor = ("junction", junction, "")
        road.lane_links = (
            None if source is None else source[1],
            None if target is None else target[1],
        )
        roads.append(road)
        by_id[road.road_id] = road

    junction_xml = []
    for junction, items in sorted(junction_connections.items()):
        junction_xml.append(f'  <junction id="{junction}" name="junction_{junction}">')
        for index, (incoming, connecting, from_lane) in enumerate(items):
            junction_xml.append(
                f'    <connection id="{index}" incomingRoad="{incoming}" '
                f'connectingRoad="{connecting}" contactPoint="start">'
                f'<laneLink from="{from_lane}" to="-1"/></connection>'
            )
        junction_xml.append("  </junction>")
    header = (
        f'  <header revMajor="1" revMinor="4" name="{escape(name)}" version="1.0" '
        'vendor="drive2sim"/>'
    )
    xodr = "\n".join(
        [
            '<?xml version="1.0" standalone="yes"?>',
            "<OpenDRIVE>",
            header,
            *(_road_xml(road, ground_z) for road in roads),
            *junction_xml,
            "</OpenDRIVE>",
            "",
        ]
    )
    group_roads = [road for road in roads if road.junction < 0]
    stats = {
        "roads": len(roads),
        "lanes": sum(len(road.lane_keys) for road in group_roads),
        "connectors": len(roads) - len(group_roads),
        "junctions": len(junction_ids),
        "multi_lane_roads": sum(len(road.lane_keys) > 1 for road in group_roads),
    }
    return xodr, stats
