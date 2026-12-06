// Sinh tự động từ drive2sim/core/schema.py bằng npm run types; không sửa tay.

export type SchemaVersion = string;
export type Source = string;
export type MapVersion = string | null;
export type Frame = "ego_pose" | "world";
export type Id = string;
export type Group = string | null;
/**
 * @minItems 2
 */
export type Centerline = [[number, number], [number, number], ...[number, number][]];
export type Width = number;
export type SpeedLimit = number | null;
export type Lanes = MapLane[];
export type Id1 = string;
export type FromLane = string;
export type ToLane = string;
export type Intersection = string | null;
/**
 * @minItems 2
 */
export type Centerline1 = [[number, number], [number, number], ...[number, number][]];
export type Width1 = number;
export type Connectors = MapConnector[];

/**
 * Schema của bản đồ làn: ``map/lanes.json`` của cảnh và ``map_lanes.json`` của gói xem trước.
 *
 * Ingest ghi bản của cảnh từ HD map của dataset (CONTRACTS mục 2.3), cùng hệ toạ độ với
 * ``ego_pose/``; stage ``export.preview`` đổi sang hệ world của run, cắt quanh quỹ đạo và ghi
 * vào gói (mục 7); ``sim/opendrive_lanes.py`` dựng ``map.xodr`` cho CARLA từ đó.
 *
 * Attributes:
 *     source: Dataset của bản đồ, ví dụ ``nuplan``.
 *     map_version: Bản đồ gốc, ví dụ ``us-nv-las-vegas-strip/9.15.1915``.
 *     frame: ``ego_pose`` (hệ của ``ego_pose/<khung>.txt`` trong cảnh) hoặc ``world`` (hệ world
 *         của run, trong gói).
 *     lanes: Các làn.
 *     connectors: Các đoạn nối giữa làn.
 */
export interface RoadMap {
  schema_version: SchemaVersion;
  source: Source;
  map_version?: MapVersion;
  frame: Frame;
  lanes?: Lanes;
  connectors?: Connectors;
}
/**
 * Một làn xe chạy trong ``map/lanes.json`` (CONTRACTS mục 2.3).
 *
 * Attributes:
 *     id: Định danh làn của bản đồ gốc (nuPlan: ``lane_fid``), dạng chuỗi.
 *     group: Nhóm làn đi cùng chiều cạnh nhau (nuPlan: ``lane_group_fid``); CARLA dựng các làn
 *         cùng nhóm thành một road nhiều làn để xe đổi làn được. ``None`` nếu bản đồ không có.
 *     centerline: Tâm làn theo chiều xe chạy, các điểm ``[x, y]`` (m) theo ``frame`` của file.
 *     width: Bề rộng làn (m).
 *     speed_limit: Tốc độ tối đa (m/s), ``None`` nếu bản đồ không ghi.
 */
export interface MapLane {
  id: Id;
  group?: Group;
  centerline: Centerline;
  width: Width;
  speed_limit?: SpeedLimit;
}
/**
 * Đoạn nối từ cuối một làn sang đầu làn khác (qua ngã tư hoặc chỗ tách, nhập làn).
 *
 * Attributes:
 *     id: Định danh của bản đồ gốc (nuPlan: ``lane_connector_fid``).
 *     from_lane: ``id`` của làn đi ra (connector bắt đầu ở cuối làn này).
 *     to_lane: ``id`` của làn đi vào (connector kết thúc ở đầu làn này).
 *     intersection: Ngã tư chứa connector (nuPlan: ``intersection_fid``), ``None`` nếu không
 *         nằm trong ngã tư.
 *     centerline: Tâm đoạn nối theo chiều xe chạy, các điểm ``[x, y]`` (m).
 *     width: Bề rộng (m).
 */
export interface MapConnector {
  id: Id1;
  from_lane: FromLane;
  to_lane: ToLane;
  intersection?: Intersection;
  centerline: Centerline1;
  width: Width1;
}
