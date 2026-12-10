// Chia chunk ở trang Chạy mới: bật thì split đang chọn được chia thành các chunk chồng nhau, mỗi chunk
// một split và một run cùng cấu hình (POST /api/chunk-groups). Xem trước qua /api/chunk-groups/preview:
// đoạn khung, đoạn mỗi chunk giữ lại khi nối (nửa đoạn chồng mỗi bên) và tên split sẽ tạo.
import { useEffect, useState } from "react";
import { asApiError, post, type ApiError } from "../api/client";
import type { ChunkGroup } from "../api/types";
import { useI18n } from "../i18n";
import { InfoTip } from "./ui";

export interface ChunkSettings {
  enabled: boolean;
  length: number;
  overlap: number;
}

export const DEFAULT_CHUNKS: ChunkSettings = { enabled: false, length: 176, overlap: 32 };

export function ChunkPlanner({
  sceneId,
  splitId,
  value,
  onChange,
  onPreview,
}: {
  sceneId: string;
  splitId: string;
  value: ChunkSettings;
  onChange: (value: ChunkSettings) => void;
  onPreview: (group: ChunkGroup | null) => void;
}) {
  const { t } = useI18n();
  const [group, setGroup] = useState<ChunkGroup | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  useEffect(() => {
    setGroup(null);
    setError(null);
    onPreview(null);
    if (!value.enabled || !sceneId || !splitId) return;
    let alive = true;
    const timer = window.setTimeout(() => {
      post<ChunkGroup>("/api/chunk-groups/preview", {
        scene_id: sceneId,
        split_id: splitId,
        length: value.length,
        overlap: value.overlap,
      })
        .then((result) => {
          if (!alive) return;
          setGroup(result);
          onPreview(result);
        })
        .catch((err) => alive && setError(asApiError(err)));
    }, 250);
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
    // onPreview là hàm của trang cha, đổi mỗi lần vẽ: không theo dõi
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sceneId, splitId, value.enabled, value.length, value.overlap]);

  const total = group ? group.chunks[group.chunks.length - 1].frame_range[1] - group.chunks[0].frame_range[0] + 1 : 0;
  const first = group ? group.chunks[0].frame_range[0] : 0;
  const pct = (frame: number) => `${((frame - first) / Math.max(total, 1)) * 100}%`;

  return (
    <div className="chunk-planner">
      <label className="row" style={{ gap: 8 }}>
        <input type="checkbox" checked={value.enabled} onChange={(e) => onChange({ ...value, enabled: e.target.checked })} />
        <span>{t("new.chunk.enable")}</span>
        <InfoTip>{t("new.chunk.info")}</InfoTip>
      </label>
      {value.enabled && (
        <>
          <div className="form-grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", marginTop: 10 }}>
            <label className="field">
              <span>{t("new.chunk.length")}</span>
              <input
                type="number"
                min={8}
                value={value.length}
                onChange={(e) => onChange({ ...value, length: Number(e.target.value) || 0 })}
              />
            </label>
            <label className="field">
              <span>{t("new.chunk.overlap")}</span>
              <input
                type="number"
                min={1}
                value={value.overlap}
                onChange={(e) => onChange({ ...value, overlap: Number(e.target.value) || 0 })}
              />
            </label>
          </div>
          {error && <p className="small" style={{ color: "var(--stop)", marginTop: 8 }}>{error.message}</p>}
          {group && (
            <div style={{ marginTop: 10 }}>
              <p className="small muted">{t("new.chunk.summary", { count: group.chunks.length, frames: total })}</p>
              <div className="chunk-bars">
                {group.chunks.map((chunk) => (
                  <div key={chunk.index} className="chunk-bar-row">
                    <span className="chunk-bar-label small">c{chunk.index + 1}</span>
                    <div className="chunk-bar-track">
                      <div
                        className="chunk-bar"
                        style={{ left: pct(chunk.frame_range[0]), width: pct(chunk.frame_range[1] + 1 - chunk.frame_range[0] + first) }}
                        title={`${chunk.frame_range[0]}–${chunk.frame_range[1]}`}
                      />
                      <div
                        className="chunk-bar owned"
                        style={{ left: pct(chunk.owned[0]), width: pct(chunk.owned[1] + 1 - chunk.owned[0] + first) }}
                        title={t("new.chunk.owned", { from: chunk.owned[0], to: chunk.owned[1] })}
                      />
                    </div>
                    <code className="small">
                      {chunk.frame_range[0]}–{chunk.frame_range[1]}
                    </code>
                    <code className="small muted">{chunk.split_id}</code>
                  </div>
                ))}
              </div>
              <p className="small muted" style={{ marginTop: 6 }}>{t("new.chunk.legend")}</p>
            </div>
          )}
        </>
      )}
    </div>
  );
}
