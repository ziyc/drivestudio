// Sinh tự động từ drive2sim/core/schema.py bằng npm run types; không sửa tay.

export type SchemaVersion = string;
export type Fingerprint = string;
export type TrackIds = string[];
export type State = "visible" | "hidden" | "deleted";
export type Frame = number;
export type T = number[];
export type Keys = ActorKey[];

/**
 * Schema của ``edit.json``: một phiên bản chỉnh actor trên gói xem trước (L3).
 *
 * Ghi ở ``d2s/edits/<edit_id>/edit.json`` và không sửa sau khi lưu. Actor không có trong
 * ``actors`` giữ nguyên bản ghi của gói.
 *
 * Attributes:
 *     package: Gói mà phiên bản dựa vào.
 *     actors: Chỉnh sửa theo ``track_id`` của gói.
 */
export interface ActorEdit {
  schema_version: SchemaVersion;
  package: ActorEditPackage;
  actors?: Actors;
}
/**
 * Gói mà phiên bản chỉnh sửa dựa vào.
 *
 * Attributes:
 *     fingerprint: SHA-256 của ``preview.json``, ``actor_poses.json``, ``human_poses.json``,
 *         ``boxes.json`` (``sim/actors.package_fingerprint``); gói xuất lại thì khác.
 *     track_ids: Mọi ``track_id`` của gói lúc tạo phiên bản (xe, người, actor chỉ có hộp).
 */
export interface ActorEditPackage {
  fingerprint: Fingerprint;
  track_ids?: TrackIds;
}
export interface Actors {
  [k: string]: ActorEditEntry;
}
/**
 * Chỉnh sửa của một actor trong ``edit.json``.
 *
 * Attributes:
 *     state: ``visible`` (vẽ), ``hidden`` (không vẽ, vẫn trong danh sách) hoặc ``deleted``
 *         (bỏ khỏi kịch bản và mọi đầu ra).
 *     keys: Điểm mốc quỹ đạo, khung tăng dần và không trùng; rỗng là giữ quỹ đạo ghi trong gói.
 *         Một mốc là dời/xoay cả quỹ đạo, nhiều mốc là sửa quỹ đạo (``sim/actors.py``).
 */
export interface ActorEditEntry {
  state?: State;
  keys?: Keys;
}
/**
 * Một điểm mốc quỹ đạo của actor: pose vật → world mới ở một khung.
 *
 * Attributes:
 *     frame: Chỉ số khung của gói (bắt đầu từ 0); actor phải có mặt ở khung này.
 *     T: Ma trận 4×4 vật → world (16 số theo hàng, cùng hệ với ``actor_poses.json``).
 */
export interface ActorKey {
  frame: Frame;
  T: T;
}
