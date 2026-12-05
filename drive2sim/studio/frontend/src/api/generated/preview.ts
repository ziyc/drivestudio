// Sinh tự động từ drive2sim/core/schema.py bằng npm run types; không sửa tay.

export type SchemaVersion = string;
export type SourceRun = string;
export type ShDegree = number;
export type SplatFormat = "ply" | "spz";
export type UpAxis = string | null;
export type Antialiased = boolean;
export type RenderMode = "default" | "ut" | "geer";
export type NearPlane = number;
export type FarPlane = number;
export type Timeline = string | null;
export type Boxes = string | null;
export type BackgroundMotion = "static" | "pvg";
export type RigidActors = string[];
export type Humans = string[];
export type Sky = string | null;
export type SkyRaw = string | null;
export type ColorAffine = string | null;
export type BoxOnlyActors = string[];
export type Omitted = string[];

/**
 * Schema của file ``preview.json`` trong gói xem trước cho Spark (CONTRACTS mục 7).
 *
 * Gói xem trước cho phép xem cảnh trong trình duyệt không cần GPU CUDA; file này ghi gói có gì
 * và thiếu gì so với model đầy đủ.
 *
 * Attributes:
 *     source_run: Thư mục run tạo ra gói, tương đối với ``D2S_WORKDIR``.
 *     sh_degree: Bậc spherical harmonics giữ lại, 0–3.
 *     splat_format: Đuôi file Gaussian của gói: ``spz`` (từ bản 0.2) hoặc ``ply`` (gói cũ).
 *     up_axis: Trục lên của hệ world, ví dụ ``-y`` (suy từ pose camera); ``None`` nếu không
 *         biết.
 *     antialiased: Model train với chế độ chống răng cưa của gsplat không; viewer chọn cách làm
 *         mờ splat theo đó.
 *     render_mode: Kiểu rasterize của model (từ bản 0.3): ``default``, ``ut`` (3DGUT) hoặc
 *         ``geer`` (3DGEER); server sensorsim vẽ đúng kiểu này.
 *     near_plane: Mặt cắt gần (m) model dùng khi vẽ (từ bản 0.3).
 *     far_plane: Mặt cắt xa (m) model dùng khi vẽ (từ bản 0.3).
 *     timeline: Tên file mốc thời gian của từng khung trong gói (từ bản 0.3), ``None`` nếu cảnh
 *         chỉ có mốc giả 10 Hz hoặc gói cũ.
 *     background_motion: Nền có đổi theo thời gian không (từ bản 0.3): ``static``, hoặc
 *         ``pvg`` (vị trí, độ mờ tính theo công thức từ file trong ``temporal``).
 *     temporal: Tên file tham số thời gian theo phần cảnh, ví dụ
 *         ``{"background": "temporal/background.npz"}`` (từ bản 0.3).
 *     rigid_actors: ``track_id`` của các xe có Gaussian riêng.
 *     humans: ``track_id`` của các người có Gaussian và skin trong gói.
 *     sky: Tên file cubemap trời trong gói, ``None`` nếu model không có trời.
 *     boxes: Tên file box và pose box từng khung của xe, người, vật biến dạng (từ bản 0.3,
 *         ``boxes.json``), để dựng ``scene.usdz`` cho CARLA từ gói; ``None`` nếu model không có
 *         node vật hoặc gói cũ.
 *     sky_raw: Tên file cubemap trời float16 không kẹp (từ bản 0.3, ``sky_cube.npz``), cho
 *         server vẽ đúng như ``EnvLight``; ``None`` ở gói cũ hoặc model không có trời.
 *     color_affine: Tên file ma trận chỉnh màu của từng ảnh (camera, khung), ``None`` nếu model
 *         không có ``Affine``.
 *     box_only_actors: ``track_id`` của actor chưa có Gaussian trong gói, chỉ hiện bằng box.
 *     omitted: Những phần của model không có trong gói, ví dụ ``["DeformableNodes"]``.
 */
export interface Preview {
  schema_version: SchemaVersion;
  source_run: SourceRun;
  sh_degree: ShDegree;
  splat_format?: SplatFormat;
  up_axis?: UpAxis;
  antialiased?: Antialiased;
  render_mode?: RenderMode;
  near_plane?: NearPlane;
  far_plane?: FarPlane;
  timeline?: Timeline;
  boxes?: Boxes;
  background_motion?: BackgroundMotion;
  temporal?: Temporal;
  rigid_actors?: RigidActors;
  humans?: Humans;
  sky?: Sky;
  sky_raw?: SkyRaw;
  color_affine?: ColorAffine;
  box_only_actors?: BoxOnlyActors;
  omitted?: Omitted;
}
export interface Temporal {
  [k: string]: string;
}
