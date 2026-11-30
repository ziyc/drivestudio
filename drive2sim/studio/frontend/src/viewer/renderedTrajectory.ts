// Đọc quỹ đạo L2 đã render cho viewer: giữ thứ tự pose và chỉ số khung của cảnh riêng biệt,
// vì đoạn render có thể bắt đầu sau khung 0, thưa khung, hoặc đi ngược thời gian.
import { Matrix4, Quaternion, Vector3 } from "three";
import type { Trajectory } from "../api/generated/trajectory";
import type { SceneCamera } from "./engine";

export interface RenderedTrajectory {
  camera: SceneCamera;
  frames: number[];
  fps: number;
  sourceCameraIndex: number;
}

/** Đổi pose wxyz sang ma trận OpenCV theo hàng, kiểm tra hệ toạ độ và phạm vi của run.
 * Viewer dùng camera phối cảnh; mô hình mắt cá vẫn đi đúng pose nhưng không tái tạo méo ảnh. */
export function readRenderedTrajectory(data: Trajectory, cameras: SceneCamera[]): RenderedTrajectory {
  if (data.schema_version !== "d2s-trajectory/0.1" || data.frame !== "drivestudio_world")
    throw new Error("trajectory: schema/world frame");
  const sourceCameraIndex = data.camera?.source_camera_id
    ? cameras.findIndex((camera) => camera.name === data.camera?.source_camera_id) : 0;
  const source = cameras[sourceCameraIndex];
  if (!source || !data.poses?.length || !Number.isFinite(data.fps) || data.fps <= 0)
    throw new Error("trajectory: camera/poses/fps");
  const width = data.camera?.width ?? source.width;
  const height = data.camera?.height ?? source.height;
  const fov = data.camera?.fov_deg;
  if (width <= 0 || height <= 0 || !Number.isFinite(width + height) ||
      (fov != null && (!Number.isFinite(fov) || fov <= 0 || fov > 180)))
    throw new Error("trajectory: dimensions/fov");
  const frames: number[] = [];
  const c2w: number[][] = [];
  const K: number[][] = [];
  for (const pose of data.poses) {
    if (!Number.isInteger(pose.frame) || pose.frame < 0 || pose.frame >= source.c2w.length)
      throw new Error("trajectory: frame out of range");
    const transform = pose.T_camera_world;
    const translation = transform.translation;
    const rotation = transform.rotation_wxyz;
    if (translation.length !== 3 || rotation.length !== 4 ||
        ![...translation, ...rotation].every((value) => typeof value === "number" && Number.isFinite(value)))
      throw new Error("trajectory: transform");
    const [w, x, y, z] = rotation as number[];
    const quaternion = new Quaternion(x, y, z, w);
    if (quaternion.lengthSq() < 1e-12) throw new Error("trajectory: zero quaternion");
    const matrix = new Matrix4().compose(new Vector3(...translation as [number, number, number]), quaternion.normalize(), new Vector3(1, 1, 1));
    // Matrix4 lưu theo cột; SceneCamera và setCameraPose đọc 16 số theo hàng.
    c2w.push(matrix.transpose().toArray());
    const intrinsics = source.K[pose.frame]?.slice();
    if (!intrinsics || intrinsics.length !== 9) throw new Error("trajectory: intrinsics");
    const sx = width / source.width, sy = height / source.height;
    if (fov != null) {
      const focal = width / (2 * Math.tan(Math.min(170, fov) * Math.PI / 360));
      K.push([focal, 0, width / 2, 0, focal, height / 2, 0, 0, 1]);
    } else {
      for (const index of [0, 1, 2]) intrinsics[index] *= sx;
      for (const index of [3, 4, 5]) intrinsics[index] *= sy;
      K.push(intrinsics);
    }
    frames.push(pose.frame);
  }
  return { camera: { name: "rendered", width, height, c2w, K }, frames, fps: data.fps, sourceCameraIndex };
}

/** Thời gian cảnh giữa hai pose, theo thứ tự video chứ không theo chỉ số khung liên tiếp. */
export function trajectorySceneFrame(trajectory: RenderedTrajectory, step: number): number {
  const clamped = Math.max(0, Math.min(step, trajectory.frames.length - 1));
  const index = Math.floor(clamped);
  const next = Math.min(index + 1, trajectory.frames.length - 1);
  return trajectory.frames[index] + (trajectory.frames[next] - trajectory.frames[index]) * (clamped - index);
}
