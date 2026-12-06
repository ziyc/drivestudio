// Lớp đường BEV: phân biệt tâm làn quan sát, làn giả định và mép đất.
import { useApi, seg } from "../api/client";
import { useI18n } from "../i18n";
import { useLive } from "../live";

type Road = {
  reference_line: { x: number; y: number }[];
  lanes: { id: number; source: string; direction: string; centerline: number[][] }[];
  quality: { length_m: number; lane_width_m: number; lane_width_source: string };
};

export function SceneRoad({ sceneId }: { sceneId: string }) {
  const { t } = useI18n();
  const live = useLive();
  const road = useApi<Road | null>(`/api/scenes/${seg(sceneId)}/road?_=${live.tick}`);
  if (!road.data) return null;
  const data = road.data;
  const points = data.lanes.flatMap(lane => lane.centerline);
  if (!points.length) return null;
  const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
  const minX = Math.min(...xs), maxY = Math.max(...ys);
  const width = Math.max(1, Math.max(...xs) - minX), height = Math.max(1, maxY - Math.min(...ys));
  const path = (pts: number[][]) => pts.map(p => `${p[0] - minX},${maxY - p[1]}`).join(" ");
  return <section className="panel">
    <div className="panel-body">
      <h3>{t("road.title")}</h3>
      <p className="small muted">{t("road.scope")}</p>
      <svg role="img" aria-label={t("road.title")} viewBox={`-5 -5 ${width + 10} ${height + 10}`} style={{ width: "100%", height: 260 }}>
        {data.lanes.map(lane => <polyline key={lane.id} points={path(lane.centerline)} fill="none" stroke={lane.source === "surface" ? "#6b7280" : lane.direction === "forward" ? "#22c55e" : "#3b82f6"} strokeWidth={1} strokeDasharray={lane.source === "assumed" ? "3 2" : undefined} />)}
      </svg>
      <p className="small">{t("road.metrics", { length: data.quality.length_m, width: data.quality.lane_width_m })} · {t(data.quality.lane_width_source === "data" ? "road.width.data" : "road.width.default")}</p>
      <p className="small muted">{t("road.legend")}</p>
    </div>
  </section>;
}
