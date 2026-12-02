// Các stage của một run vẽ thành một làn đường: mỗi stage một đoạn, vạch đứt giữa các đoạn. Đoạn xong
// có vạch xanh dưới đáy, lỗi vạch đỏ, đang chạy có vạch vàng chạy dọc và thanh tiến độ. Dùng ở màn
// hình chạy mới (xem trước) và màn hình run (trạng thái thật).
import { Check, CircleDashed, Database, Loader2, X } from "lucide-react";
import { useI18n } from "../i18n";

export interface RoadStage {
  stage_id: string;
  status: string;
  cached?: boolean;
  note?: string;
  fraction?: number | null;
  /** Stage dùng LiDAR (lidar_usage của run, SPEC mục 8B). */
  lidar?: boolean;
}

function StageIcon({ stage }: { stage: RoadStage }) {
  if (stage.cached) return <Database size={15} />;
  if (stage.status === "succeeded") return <Check size={15} />;
  if (stage.status === "failed") return <X size={15} />;
  if (stage.status === "running") return <Loader2 size={15} />;
  return <CircleDashed size={15} />;
}

export function StageRoad({
  stages,
  onSelect,
}: {
  stages: RoadStage[];
  onSelect?: (stageId: string, status: string) => void;
}) {
  const { t } = useI18n();
  return (
    <ol className="road" aria-label={t("run.stages.title")}>
      {stages.map((stage) => {
        const noteText = stage.note ?? t(`common.status.${stage.status}`);
        const interactive = Boolean(onSelect);
        return (
          <li
            key={stage.stage_id}
            className={`${stage.status}${interactive ? " clickable" : ""}`}
            title={`${stage.stage_id} — ${noteText}`}
            role={interactive ? "button" : undefined}
            tabIndex={interactive ? 0 : undefined}
            onClick={interactive ? () => onSelect!(stage.stage_id, stage.status) : undefined}
            onKeyDown={
              interactive
                ? (e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSelect!(stage.stage_id, stage.status);
                    }
                  }
                : undefined
            }
          >
            <div className="stage row" style={{ gap: 6 }}>
              <span className="ellipsis">{stage.stage_id}</span>
              {stage.lidar && <span className="tag lidar-tag">{t("run.stages.lidar")}</span>}
            </div>
            <div className="note">
              <StageIcon stage={stage} />
              <span className="ellipsis">{noteText}</span>
            </div>
            {stage.status === "running" && stage.fraction != null && (
              <span className="bar" style={{ width: `${Math.round(stage.fraction * 100)}%` }} />
            )}
          </li>
        );
      })}
    </ol>
  );
}
