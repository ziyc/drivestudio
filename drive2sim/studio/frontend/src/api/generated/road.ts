// Sinh tự động từ drive2sim/core/schema.py bằng npm run types; không sửa tay.

export type SchemaVersion = string;
export type SceneId = string;
export type DrivingSide = "right" | "left";
export type S = number;
export type X = number;
export type Y = number;
export type Z = number;
export type Heading = number;
export type Left = number | null;
export type Right = number | null;
export type GroundPoints = number;
export type ReferenceLine = RoadStation[];
export type LaneOffset = number;
export type Id = number;
export type Kind = "driving" | "shoulder";
export type Direction = "forward" | "backward";
export type Offset = number;
export type Width = number;
export type Source = "observed" | "assumed" | "surface";
export type Support = number;
export type Centerline = [unknown, unknown, unknown][];
export type Predecessor = number | null;
export type Successor = number | null;
export type Lanes = RoadLane[];
export type Backend = string;
export type GeometrySource = "lidar" | "depth" | "trajectory";
export type Version = string;
export type FramesUsed = number;
export type PoseSource = string;
export type LidarColumns = number;
export type InstancesSource = "artifact" | "scene" | "none";
export type TracksUsed = number;
export type LengthM = number;
export type DrivingLanes = number;
export type ForwardLanes = number;
export type BackwardLanes = number;
export type LaneWidthM = number;
export type LaneWidthSource = "data" | "default";
export type EgoInSurface = number | null;
export type SurfaceCoverage = number | null;
export type TrackPoints = number;
export type TrackInLane = number | null;
export type TrackInSameDirectionLane = number | null;
export type SurfaceWidthM = number | null;
export type PlanviewMaxErrorM = number | null;
export type Valid = boolean;
export type Parser = string;
export type Errors = string[];
export type Geometries = number;
export type MaxGapM = number;

/**
 * Schema của ``road.json``: lớp đường của một cảnh do ``prep.road`` dựng (G4).
 *
 * Mọi toạ độ ở hệ ``world`` của cảnh (cùng hệ với ``ego_pose/``). ``map.xodr`` cùng thư mục là
 * OpenDRIVE dựng từ đúng dữ liệu này. Xem docs/drive2sim/ROAD_DATA.md.
 *
 * Attributes:
 *     scene_id: Cảnh của đường.
 *     driving_side: Luật đi bên phải (``right``) hay trái.
 *     reference_line: Các trạm dọc đường tham chiếu (quỹ đạo xe mình đã làm mượt) kèm mép mặt
 *         đường và cao độ.
 *     lane_offset: Độ lệch của đường tim (làn 0) so với đường tham chiếu (m, dương sang trái),
 *         như ``laneOffset`` của OpenDRIVE.
 *     lanes: Các làn, sắp theo id giảm dần (trái sang phải).
 *     provenance: Nguồn gốc.
 *     quality: Số đo chất lượng.
 *     validation: Kết quả kiểm ``map.xodr``.
 */
export interface RoadFile {
  schema_version: SchemaVersion;
  scene_id: SceneId;
  driving_side?: DrivingSide;
  reference_line: ReferenceLine;
  lane_offset?: LaneOffset;
  lanes: Lanes;
  provenance: RoadProvenance;
  quality?: RoadQuality;
  validation?: RoadValidation | null;
}
/**
 * Mặt đường tại một trạm dọc đường tham chiếu.
 *
 * Attributes:
 *     s: Khoảng cách dọc đường tham chiếu (m).
 *     x: Toạ độ x của điểm tham chiếu trong ``world``.
 *     y: Toạ độ y của điểm tham chiếu trong ``world``.
 *     z: Cao độ mặt đường (m, ``world``).
 *     heading: Hướng tiếp tuyến (rad, từ trục x).
 *     left: Mép trái của mặt đường LiDAR, khoảng cách ngang từ đường tham chiếu (m, >= 0);
 *         ``None`` nếu không đủ điểm đất.
 *     right: Mép phải tương tự (m, >= 0).
 *     ground_points: Số điểm đất LiDAR quanh trạm.
 */
export interface RoadStation {
  s: S;
  x: X;
  y: Y;
  z: Z;
  heading: Heading;
  left?: Left;
  right?: Right;
  ground_points?: GroundPoints;
}
/**
 * Một làn của đường trong ``road.json``.
 *
 * Attributes:
 *     id: Id làn theo OpenDRIVE: âm ở bên phải đường tim (chạy cùng chiều đường tham chiếu),
 *         dương ở bên trái; ``0`` không dùng.
 *     kind: ``driving`` (làn xe chạy) hoặc ``shoulder`` (lề, từ mặt đường LiDAR).
 *     direction: Chiều xe chạy so với chiều đi của xe mình (``forward``) hay ngược lại.
 *     offset: Độ lệch ngang của tâm làn so với đường tham chiếu (m, dương sang trái).
 *     width: Bề rộng làn (m).
 *     source: ``observed`` (có xe chạy trong làn, kể cả xe mình), ``assumed`` (thêm theo mặc
 *         định, ví dụ làn ngược chiều khi không thấy xe ngược chiều), ``surface`` (lề lấy từ
 *         mặt đường LiDAR).
 *     support: Số điểm quỹ đạo (xe mình cộng track) rơi vào làn.
 *     centerline: Đường tâm làn trong hệ ``world`` của cảnh, ``[x, y, z]`` mỗi điểm.
 *     predecessor: Làn đi trước (``None``: bản tối thiểu chỉ có một đoạn đường).
 *     successor: Làn đi sau (``None`` như trên).
 */
export interface RoadLane {
  id: Id;
  kind?: Kind;
  direction?: Direction;
  offset: Offset;
  width: Width;
  source?: Source;
  support?: Support;
  centerline?: Centerline;
  predecessor?: Predecessor;
  successor?: Successor;
}
/**
 * Nguồn gốc của ``road.json``.
 *
 * Attributes:
 *     backend: Tên backend (``lidar_traj``).
 *     version: Phiên bản stage ``prep.road``.
 *     params: Tham số đã dùng.
 *     frames_used: Số khung LiDAR đã dùng để tách mặt đất.
 *     pose_source: Nguồn pose LiDAR (``lidar_pose``, ``ego_pose``).
 *     lidar_columns: Số cột ``float32`` của file LiDAR.
 *     instances_source: ``artifact`` (instances truyền vào), ``scene`` (``instances/`` của
 *         cảnh) hoặc ``none``.
 *     tracks_used: Số track xe đang chạy dùng để tìm làn.
 */
export interface RoadProvenance {
  backend: Backend;
  geometry_source?: GeometrySource;
  version: Version;
  params?: Params;
  frames_used?: FramesUsed;
  pose_source?: PoseSource;
  lidar_columns?: LidarColumns;
  instances_source?: InstancesSource;
  tracks_used?: TracksUsed;
}
export interface Params {
  [k: string]: unknown;
}
/**
 * Số đo chất lượng của đường dựng được (không có HD map chuẩn để so).
 *
 * Attributes:
 *     length_m: Chiều dài đường tham chiếu (m).
 *     driving_lanes: Số làn xe chạy.
 *     forward_lanes: Số làn cùng chiều xe mình.
 *     backward_lanes: Số làn ngược chiều.
 *     lane_width_m: Bề rộng làn dùng cho xodr (m).
 *     lane_width_source: ``data`` (đo từ khoảng cách cụm làn) hoặc ``default``.
 *     ego_in_surface: Tỉ lệ điểm quỹ đạo xe mình nằm trong mặt đường LiDAR (0–1).
 *     surface_coverage: Tỉ lệ trạm có mép mặt đường LiDAR ở cả hai phía (0–1).
 *     track_points: Số điểm track xe đang chạy nằm trong đoạn đường.
 *     track_in_lane: Tỉ lệ điểm track xe chạy nằm trong một làn xe chạy bất kỳ (0–1).
 *     track_in_same_direction_lane: Tỉ lệ nằm trong làn đúng chiều chạy (0–1).
 *     surface_width_m: Bề rộng mặt đường LiDAR trung vị (m).
 *     planview_max_error_m: Sai lệch lớn nhất giữa planView và đường tham chiếu (m).
 */
export interface RoadQuality {
  length_m?: LengthM;
  driving_lanes?: DrivingLanes;
  forward_lanes?: ForwardLanes;
  backward_lanes?: BackwardLanes;
  lane_width_m?: LaneWidthM;
  lane_width_source?: LaneWidthSource;
  ego_in_surface?: EgoInSurface;
  surface_coverage?: SurfaceCoverage;
  track_points?: TrackPoints;
  track_in_lane?: TrackInLane;
  track_in_same_direction_lane?: TrackInSameDirectionLane;
  surface_width_m?: SurfaceWidthM;
  planview_max_error_m?: PlanviewMaxErrorM;
}
/**
 * Kết quả kiểm ``map.xodr`` (đọc lại và kiểm cấu trúc).
 *
 * Attributes:
 *     valid: ``True`` khi không có lỗi.
 *     parser: Bộ kiểm đã dùng (``xml``: ElementTree + kiểm cấu trúc của drive2sim).
 *     errors: Lỗi tìm thấy (tiếng Anh, kỹ thuật).
 *     geometries: Số phần tử ``geometry`` trong planView.
 *     max_gap_m: Khoảng hở lớn nhất giữa điểm cuối geometry và điểm đầu geometry sau (m).
 */
export interface RoadValidation {
  valid: Valid;
  parser?: Parser;
  errors?: Errors;
  geometries?: Geometries;
  max_gap_m?: MaxGapM;
}
