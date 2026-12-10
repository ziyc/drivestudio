// Chỉnh actor trên gói xem trước theo phiên bản (L3): cùng thuật toán với drive2sim/sim/actors.py.
// Mỗi actor có `state` (visible, hidden, deleted) và điểm mốc `keys = [{frame, T}]`. Ở mỗi mốc có
// delta world D_k = T_k · R_k⁻¹ (R_k là pose ghi trong gói ở khung đó); khung f lấy pose mới
// P_f = D(f) · R_f với D(f) là delta của mốc gần nhất (trước mốc đầu, sau mốc cuối) hoặc nội suy
// giữa hai mốc (dời tuyến tính, xoay slerp). R_f = null (actor vắng) thì vẫn null. Ca kiểm chung
// tests/drive2sim/fixtures/actor_edit_cases.json chạy ở cả pytest và `npm test`.
// File này không dùng three.js để `node --test` chạy thẳng được; ma trận 4×4 theo hàng (16 số).
//
// Gồm: toán ma trận và quaternion (multiply, inverseRigid, quatFromMatrix, matrixFromQuat, slerp,
// blendDelta); editTrack, applyActorEdit (áp phiên bản); emptyEdit, withState, withKey, withoutKey
// (sửa phiên bản, trả bản mới); diffEdits (so sánh hai phiên bản); editSummary.
import type { ActorEdit, ActorEditEntry } from "../api/generated/actoredit";

export type Matrix = number[];
export type Pose = Matrix | null;
type Quat = [number, number, number, number]; // w, x, y, z

/** Ngưỡng dot coi hai quaternion trùng hướng (nội suy tuyến tính); như SLERP_LINEAR_DOT ở Python. */
const SLERP_LINEAR_DOT = 0.9995;
export const EDIT_SCHEMA = "d2s-actoredit/0.1";

export function multiply(a: Matrix, b: Matrix): Matrix {
  const out = new Array<number>(16);
  for (let r = 0; r < 4; r++)
    for (let c = 0; c < 4; c++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) sum += a[r * 4 + k] * b[k * 4 + c];
      out[r * 4 + c] = sum;
    }
  return out;
}

/** Nghịch đảo phép biến đổi cứng [Rᵀ, −Rᵀ t]. */
export function inverseRigid(m: Matrix): Matrix {
  const out = new Array<number>(16).fill(0);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) out[i * 4 + j] = m[j * 4 + i];
    out[i * 4 + 3] = -(m[0 * 4 + i] * m[3] + m[1 * 4 + i] * m[7] + m[2 * 4 + i] * m[11]);
  }
  out[15] = 1;
  return out;
}

/** Quaternion wxyz (w ≥ 0) của phần xoay (Shepperd), như quat_from_matrix ở Python. */
export function quatFromMatrix(m: Matrix): Quat {
  const [m00, m01, m02] = [m[0], m[1], m[2]];
  const [m10, m11, m12] = [m[4], m[5], m[6]];
  const [m20, m21, m22] = [m[8], m[9], m[10]];
  const trace = m00 + m11 + m22;
  let q: Quat;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1);
    q = [0.25 / s, (m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s];
  } else if (m00 > m11 && m00 > m22) {
    const s = 2 * Math.sqrt(1 + m00 - m11 - m22);
    q = [(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s];
  } else if (m11 > m22) {
    const s = 2 * Math.sqrt(1 + m11 - m00 - m22);
    q = [(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s];
  } else {
    const s = 2 * Math.sqrt(1 + m22 - m00 - m11);
    q = [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s];
  }
  const norm = Math.hypot(...q);
  const sign = q[0] < 0 ? -1 : 1;
  return q.map((v) => (v * sign) / norm) as Quat;
}

export function matrixFromQuat(q: Quat, t: number[]): Matrix {
  const [w, x, y, z] = q;
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), t[0],
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), t[1],
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y), t[2],
    0, 0, 0, 1,
  ];
}

export function slerp(a: Quat, b: Quat, alpha: number): Quat {
  let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  let other = b;
  if (dot < 0) {
    other = b.map((v) => -v) as Quat;
    dot = -dot;
  }
  let q: number[];
  if (dot > SLERP_LINEAR_DOT) {
    q = a.map((v, i) => v + (other[i] - v) * alpha);
  } else {
    const theta = Math.acos(Math.min(1, dot));
    const sinTheta = Math.sin(theta);
    const wa = Math.sin((1 - alpha) * theta) / sinTheta;
    const wb = Math.sin(alpha * theta) / sinTheta;
    q = a.map((v, i) => wa * v + wb * other[i]);
  }
  const norm = Math.hypot(...q);
  return q.map((v) => v / norm) as Quat;
}

/** Delta giữa hai delta: dời tuyến tính, xoay slerp; alpha 0 là a. */
export function blendDelta(a: Matrix, b: Matrix, alpha: number): Matrix {
  if (alpha <= 0) return a.slice();
  if (alpha >= 1) return b.slice();
  const q = slerp(quatFromMatrix(a), quatFromMatrix(b), alpha);
  const t = [3, 7, 11].map((i) => a[i] + (b[i] - a[i]) * alpha);
  return matrixFromQuat(q, t);
}

/**
 * Pose từng khung của một actor sau khi áp chỉnh sửa của nó (như edit_track ở Python). Ném lỗi
 * nếu một mốc ở ngoài dải khung hoặc ở khung actor vắng mặt.
 */
export function editTrack(entry: ActorEditEntry, poses: Pose[]): Pose[] {
  if ((entry.state ?? "visible") !== "visible") return poses.map(() => null);
  const keys = entry.keys ?? [];
  if (!keys.length) return poses.map((pose) => (pose ? pose.slice() : null));
  const frames: number[] = [];
  const deltas: Matrix[] = [];
  for (const key of keys) {
    const recorded = poses[key.frame];
    if (key.frame >= poses.length || !recorded) throw new Error(`key at frame ${key.frame}: actor is absent in that frame`);
    frames.push(key.frame);
    deltas.push(multiply(key.T, inverseRigid(recorded)));
  }
  const last = frames.length - 1;
  let segment = 0;
  return poses.map((pose, f) => {
    if (!pose) return null;
    let delta: Matrix;
    if (f <= frames[0]) delta = deltas[0];
    else if (f >= frames[last]) delta = deltas[last];
    else {
      while (frames[segment + 1] < f) segment++;
      const alpha = (f - frames[segment]) / (frames[segment + 1] - frames[segment]);
      delta = blendDelta(deltas[segment], deltas[segment + 1], alpha);
    }
    return multiply(delta, pose);
  });
}

/** File pose của gói (actor_poses.json, human_poses.json). */
export interface PoseTable {
  track_ids: string[];
  T_object_world: Pose[][];
}

/**
 * Áp một phiên bản lên file pose của gói (như apply_actor_edit ở Python). Track có mốc không hợp
 * lệ với gói (gói đã xuất lại) giữ bản ghi và được trả trong `errors`, không ném lỗi.
 */
export function applyActorEdit(edit: ActorEdit, recorded: PoseTable): { table: PoseTable; errors: Record<string, string> } {
  const table = recorded.T_object_world.map((row) => row.slice());
  const errors: Record<string, string> = {};
  recorded.track_ids.forEach((trackId, index) => {
    const entry = edit.actors?.[trackId];
    if (!entry) return;
    try {
      const column = editTrack(entry, table.map((row) => row[index]));
      column.forEach((pose, f) => (table[f][index] = pose));
    } catch (err) {
      errors[trackId] = String(err instanceof Error ? err.message : err);
    }
  });
  return { table: { track_ids: recorded.track_ids, T_object_world: table }, errors };
}

export function emptyEdit(fingerprint: string, trackIds: string[]): ActorEdit {
  return { schema_version: EDIT_SCHEMA, package: { fingerprint, track_ids: trackIds }, actors: {} };
}

/** Bỏ mục không đổi gì (visible, không mốc) để edit.json chỉ ghi actor bị chỉnh. */
function tidy(edit: ActorEdit, trackId: string, entry: ActorEditEntry): ActorEdit {
  const actors = { ...(edit.actors ?? {}) };
  if ((entry.state ?? "visible") === "visible" && !(entry.keys ?? []).length) delete actors[trackId];
  else actors[trackId] = entry;
  return { ...edit, actors };
}

export function withState(edit: ActorEdit, trackId: string, state: "visible" | "hidden" | "deleted"): ActorEdit {
  const entry = edit.actors?.[trackId] ?? {};
  return tidy(edit, trackId, { ...entry, state, keys: entry.keys ?? [] });
}

/** Thêm hoặc thay mốc ở khung `frame`; `replaceAll` (chế độ "cả quỹ đạo") thì chỉ giữ mốc này. */
export function withKey(edit: ActorEdit, trackId: string, frame: number, T: Matrix, replaceAll = false): ActorEdit {
  const entry = edit.actors?.[trackId] ?? {};
  const others = replaceAll ? [] : (entry.keys ?? []).filter((key) => key.frame !== frame);
  const keys = [...others, { frame, T: T.slice() }].sort((a, b) => a.frame - b.frame);
  return tidy(edit, trackId, { state: entry.state ?? "visible", keys });
}

export function withoutKey(edit: ActorEdit, trackId: string, frame: number): ActorEdit {
  const entry = edit.actors?.[trackId] ?? {};
  return tidy(edit, trackId, { state: entry.state ?? "visible", keys: (entry.keys ?? []).filter((key) => key.frame !== frame) });
}

/** Đặt lại actor về bản ghi (bỏ mọi chỉnh sửa của nó). */
export function withoutActor(edit: ActorEdit, trackId: string): ActorEdit {
  return tidy(edit, trackId, {});
}

export interface ActorDiff {
  track_id: string;
  /** Trạng thái ở a và b (visible nếu không ghi). */
  state: [string, string] | null;
  /** Mốc khác nhau (khung hoặc ma trận). */
  keys: boolean;
}

function sameKeys(a: ActorEditEntry | undefined, b: ActorEditEntry | undefined): boolean {
  const ka = a?.keys ?? [];
  const kb = b?.keys ?? [];
  return ka.length === kb.length && ka.every((key, i) => key.frame === kb[i].frame && key.T.every((v, j) => Math.abs(v - kb[i].T[j]) < 1e-9));
}

/** Actor khác nhau giữa hai phiên bản: đổi `state`, đổi `keys`; sắp theo track id. */
export function diffEdits(a: ActorEdit, b: ActorEdit): ActorDiff[] {
  const ids = [...new Set([...Object.keys(a.actors ?? {}), ...Object.keys(b.actors ?? {})])].sort();
  const out: ActorDiff[] = [];
  for (const id of ids) {
    const ea = a.actors?.[id];
    const eb = b.actors?.[id];
    const sa = ea?.state ?? "visible";
    const sb = eb?.state ?? "visible";
    const keys = !sameKeys(ea, eb);
    if (sa !== sb || keys) out.push({ track_id: id, state: sa !== sb ? [sa, sb] : null, keys });
  }
  return out;
}

/** Hai phiên bản có cùng nội dung chỉnh sửa không (để biết còn thay đổi chưa lưu). */
export function sameEdit(a: ActorEdit, b: ActorEdit): boolean {
  return diffEdits(a, b).length === 0;
}

export function editSummary(edit: ActorEdit): { hidden: number; deleted: number; moved: number } {
  const entries = Object.values(edit.actors ?? {});
  return {
    hidden: entries.filter((e) => e.state === "hidden").length,
    deleted: entries.filter((e) => e.state === "deleted").length,
    moved: entries.filter((e) => (e.state ?? "visible") === "visible" && (e.keys ?? []).length > 0).length,
  };
}

/** Nhận ra nội dung làm ảnh gói khác checkpoint gốc, kể cả phiên bản đã lưu vừa mở lại. */
export function hasActorChanges(edit: ActorEdit | null): boolean {
  return Object.values(edit?.actors ?? {}).some(
    (entry) => (entry.state ?? "visible") !== "visible" || (entry.keys?.length ?? 0) > 0,
  );
}
