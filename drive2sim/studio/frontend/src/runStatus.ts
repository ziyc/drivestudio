// Trạng thái run hiện trên Studio. Run Kaggle giữ trạng thái cũ trên máy tới khi tải kết quả về
// ("pending" với lần đẩy đầu, "failed" của lần trước khi đã đẩy lại để chạy tiếp), dù notebook
// đang chạy hay đã xong; Studio đọc trạng thái notebook lần hỏi gần nhất (trường "remote" của
// /api/runs, có khi chưa tải kết quả lần đẩy mới nhất) để hiện đúng:
//   chưa đẩy lên            → not_pushed
//   đang chờ máy Kaggle     → pending
//   đang chạy trên Kaggle   → running
//   xong, chưa tải về       → remote_done
//   lỗi, huỷ, chưa tải về   → remote_failed
//   chưa hỏi được Kaggle    → remote_unknown (ví dụ run đẩy bằng tài khoản Kaggle khác)
import type { RunAssets, RunRecord } from "./api/types";

export interface RemoteState {
  pushed: boolean;
  status: string | null;
  checked_utc: string | null;
}

export type RunItem = RunRecord & {
  remote?: RemoteState | null;
  train_params?: Record<string, unknown>;
  assets?: RunAssets;
};

export function runStatus(run: RunItem, live?: string): string {
  const status = live ?? run.status;
  const remote = run.remote;
  // Chỉ bỏ qua trạng thái remote khi không có remote, hoặc sự kiện trực tiếp đổi trạng thái khác
  // với run.status trên đĩa (vd run đang chạy/xong tại máy); sự kiện khởi tạo của SSE phát lại đúng
  // run.status cũ ("pending") của run Kaggle chưa tải về thì vẫn hiện trạng thái phía Kaggle.
  if (!remote || (live && live !== run.status)) return status;
  if (!remote.pushed) return "not_pushed";
  switch (remote.status) {
    case "running":
      return "running";
    case "queued":
    case "new":
      return "pending";
    case "complete":
      return "remote_done";
    case "error":
    case "cancel_requested":
    case "cancel_acknowledged":
      return "remote_failed";
    default:
      return "remote_unknown";
  }
}
