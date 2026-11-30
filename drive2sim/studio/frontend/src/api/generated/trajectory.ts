// Sinh tự động từ drive2sim/core/schema.py bằng npm run types; không sửa tay.

export type SchemaVersion = string;
export type Frame = string;
export type SourceCameraId = string | null;
export type Model = ("opencv_pinhole" | "opencv_fisheye" | "ftheta") | null;
export type Width = number | null;
export type Height = number | null;
export type FovDeg = number | null;
export type Fps = number;
/**
 * @minItems 1
 */
export type Poses = [TrajectoryPose, ...TrajectoryPose[]];
export type Frame1 = number;
export type TimestampUs = number | null;
/**
 * @minItems 3
 * @maxItems 3
 */
export type Translation = [unknown, unknown, unknown];
/**
 * @minItems 4
 * @maxItems 4
 */
export type RotationWxyz = [unknown, unknown, unknown, unknown];

/**
 * Schema của ``trajectory.json``: quỹ đạo camera cho render L2 (CONTRACTS mục 8.1).
 *
 * Stage ``render.novel`` ghi file này cạnh video đã render; ``d2s render novel --trajectory``
 * đọc lại file cùng định dạng.
 *
 * Attributes:
 *     frame: Hệ toạ độ của mọi pose trong ``poses`` (ví dụ ``drivestudio_world``); phải khớp
 *         ``world_frame`` của renderer.
 *     camera: Cấu hình camera ảo.
 *     fps: Số khung hình mỗi giây của video đầu ra, dương.
 *     poses: Danh sách pose theo thứ tự phát, ít nhất một phần tử.
 */
export interface Trajectory {
  schema_version: SchemaVersion;
  frame: Frame;
  camera?: TrajectoryCamera;
  fps: Fps;
  poses: Poses;
}
/**
 * Thông số camera ảo trong ``trajectory.json`` (CONTRACTS mục 8.1).
 *
 * Các trường để trống sẽ lấy theo ``source_camera_id`` (hoặc camera đầu của split) như lúc train.
 *
 * Attributes:
 *     source_camera_id: Camera nguồn của cảnh dùng để lấy chỉnh màu và bầu trời.
 *     model: Mô hình ống kính ảo: ``opencv_pinhole``, ``opencv_fisheye`` hoặc ``ftheta``.
 *     width: Chiều rộng ảnh đầu ra, pixel.
 *     height: Chiều cao ảnh đầu ra, pixel.
 *     fov_deg: Góc nhìn ngang (độ) khi đổi mô hình camera hoặc ghi đè góc nhìn.
 */
export interface TrajectoryCamera {
  source_camera_id?: SourceCameraId;
  model?: Model;
  width?: Width;
  height?: Height;
  fov_deg?: FovDeg;
}
/**
 * Một khung và pose camera trong ``trajectory.json`` (CONTRACTS mục 8.1).
 *
 * Attributes:
 *     frame: Chỉ số khung của run (bắt đầu từ 0).
 *     timestamp_us: Mốc thời gian thật của khung (micro giây); bỏ trống khi cảnh dùng mốc giả.
 *     T_camera_world: Phép biến đổi cứng từ camera sang hệ ``frame`` của quỹ đạo.
 */
export interface TrajectoryPose {
  frame: Frame1;
  timestamp_us?: TimestampUs;
  T_camera_world: Transform;
}
/**
 * Một phép biến đổi cứng (xoay và dịch) ghi trong file YAML/JSON của tool.
 *
 * Dùng cho các trường ``T_<a>_<b>``, theo quy ước NCore: ``T_a_b`` đưa điểm từ hệ ``a`` sang hệ
 * ``b`` (CONTRACTS mục 1).
 *
 * Attributes:
 *     translation: Dịch chuyển ``[x, y, z]``, đơn vị mét.
 *     rotation_wxyz: Quaternion đơn vị theo thứ tự ``[w, x, y, z]``.
 */
export interface Transform {
  translation: Translation;
  rotation_wxyz: RotationWxyz;
}
