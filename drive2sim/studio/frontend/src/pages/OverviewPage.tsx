// Không gian làm việc: ưu tiên run cần chú ý, công việc đang chạy và kết quả gần đây.
// Inspector chỉ dùng thông tin workspace, cache và việc nền thật từ API.
import { Play, Plus } from "lucide-react";
import { useMemo, useState } from "react";
import { useApi } from "../api/client";
import type { CacheList, List, Manifest, ReportRow } from "../api/types";
import { useApproaches } from "../components/ConfigText";
import { IngestDrawer } from "../components/IngestDrawer";
import { SceneThumb } from "../components/SceneThumb";
import { ago, bytes, Empty, ErrorBox, fixed, Loading, PageHead, Panel, Status } from "../components/ui";
import { useI18n } from "../i18n";
import { isComparable } from "../metrics";
import { useLive } from "../live";
import { href } from "../router";
import { runStatus, type RunItem } from "../runStatus";
import { SceneCard } from "./ScenesPage";

export function OverviewPage() {
  const { t, locale } = useI18n();
  const live = useLive();
  const approaches = useApproaches();
  const runs = useApi<List<RunItem>>(`/api/runs?_=${live.tick}`);
  const scenes = useApi<List<Manifest>>(`/api/scenes?_=${live.tick}`);
  const report = useApi<List<ReportRow>>(`/api/report?_=${live.tick}`);
  const cache = useApi<CacheList>("/api/cache");
  const [adding, setAdding] = useState(false);
  const all = runs.data?.items ?? [];
  const runningRuns = all.filter((run) => runStatus(run, live.statuses[run.run_id]) === "running");
  const pendingRuns = all.filter((run) => runStatus(run, live.statuses[run.run_id]) === "pending");
  const active = [...runningRuns, ...pendingRuns];
  const attention = all.filter((run) => ["failed", "remote_done", "remote_failed", "remote_unknown", "not_pushed"].includes(runStatus(run, live.statuses[run.run_id])));
  const nameOf = (run: RunItem) => approaches?.[run.approach.approach_id]?.name ?? run.approach.approach_id;
  const leaders = useMemo(() => {
    const best = new Map<string, ReportRow>();
    for (const row of report.data?.items ?? []) {
      if (row.avg_error == null || !isComparable(row)) continue;
      const key = `${row.scene_id}/${row.split_id}`;
      if ((best.get(key)?.avg_error ?? Infinity) > row.avg_error) best.set(key, row);
    }
    return [...best.values()].slice(0, 5);
  }, [report.data]);
  return (
    <div className="page">
      <PageHead title={t("overview.page.title")} info={t("overview.page.lede")} actions={<>
        <button className="btn ghost" onClick={() => setAdding(true)}><Plus size={16} />{t("scenes.action.add")}</button>
        <a className="btn primary" href={href({ page: "new" })}><Play size={16} />{t("nav.menu.new_run")}</a>
      </>} />
      <div className={`stat-row${pendingRuns.length > 0 ? "" : " cols-3"}`}>
        <a className="stat stat-link" href={href({ page: "scenes" })}>
          <span className="label">{t("nav.menu.scenes")}</span>
          <span className="value">{scenes.data?.total ?? "–"}</span>
        </a>
        <a className="stat stat-link" href={href({ page: "runs" })}>
          <span className="label">{t("nav.menu.runs")}</span>
          <span className="value">{runs.data?.total ?? "–"}</span>
        </a>
        <a className="stat stat-link" href={href({ page: "runs", status: "running" })}>
          <span className="label">{t("common.status.running")}</span>
          <span className="value">{runs.data ? runningRuns.length : "–"}</span>
        </a>
        {pendingRuns.length > 0 && (
          <a className="stat stat-link" href={href({ page: "runs", status: "pending" })}>
            <span className="label">{t("common.status.pending")}</span>
            <span className="value">{pendingRuns.length}</span>
          </a>
        )}
      </div>
      <div className="workspace-grid">
        <div className="workspace-main">
          <ErrorBox error={runs.error} onRetry={runs.reload} />
          {attention.length > 0 && <div className="attention-row">
            <div><strong>{t("workspace.attention")}</strong><p className="small muted">{t("workspace.attention.detail", { count: attention.length })}</p></div>
            <a className="btn" href={href({ page: "run", runId: attention[0].run_id })}>{t("workspace.run.open")}</a>
          </div>}
          <Panel title={t("overview.active.title")} flush>
            {!runs.data && !runs.error && <Loading />}
            {runs.data && active.length === 0 && <Empty title={t("overview.active.none")} action={<a className="btn" href={href({ page: "new" })}>{t("nav.menu.new_run")}</a>} />}
            {active.map((run) => {
              const progress = live.progress[run.run_id];
              const done = (run.stages ?? []).filter((stage) => stage.status === "succeeded").length;
              const fraction = (done + (progress?.fraction ?? 0)) / Math.max(1, (run.stages ?? []).length);
              return <a className="work-item" key={run.run_id} href={href({ page: "run", runId: run.run_id })}>
                <div className="work-thumb"><SceneThumb sceneId={run.scene_id} /></div>
                <div className="work-description">
                  <div className="work-title"><strong>{nameOf(run)}</strong><Status value={runStatus(run, live.statuses[run.run_id])} /></div>
                  <div className="small muted">{run.scene_id} · {run.executor}</div>
                  <div className="small muted">{progress ? `${progress.stage_id ?? ""} ${progress.message}` : t("overview.active.stages", { done, total: (run.stages ?? []).length })}</div>
                  <div className={`progress${progress?.fraction == null ? " indeterminate" : ""}`}><i style={{ width: `${Math.min(100, fraction * 100)}%` }} /></div>
                </div>
              </a>;
            })}
          </Panel>
          <Panel title={t("overview.recent.title")} tools={<a className="btn ghost sm" href={href({ page: "runs" })}>{t("overview.recent.all")}</a>} flush>
            {runs.data && all.length === 0 && <Empty title={t("runs.empty.title")} />}
            {all.length > 0 && <div className="table-wrap"><table><thead><tr>
              <th>{t("runs.table.approach")}</th><th>{t("runs.table.scene")}</th><th>{t("runs.table.status")}</th><th className="num">{t("runs.table.created")}</th>
            </tr></thead><tbody>{all.slice(0, 8).map((run) => <tr key={run.run_id}>
              <td><a className="run-name" href={href({ page: "run", runId: run.run_id })}>{nameOf(run)}</a><span className="run-id">{run.run_id}</span></td>
              <td>{run.scene_id}<div className="small muted">{run.split_id}</div></td>
              <td><Status value={runStatus(run, live.statuses[run.run_id])} /></td>
              <td className="num muted nowrap">{ago(run.created_utc ?? null, locale)}</td>
            </tr>)}</tbody></table></div>}
          </Panel>
          <ErrorBox error={scenes.error} onRetry={scenes.reload} />
          {(scenes.data?.items.length ?? 0) > 0 && <Panel title={t("nav.menu.scenes")} tools={<a className="btn ghost sm" href={href({ page: "scenes" })}>{t("overview.scenes.all")}</a>}>
            <div className="cards">{scenes.data!.items.slice(0, 3).map((manifest) => <SceneCard key={manifest.scene_id} manifest={manifest} />)}</div>
          </Panel>}
        </div>
        <aside className="inspector">
          <h2>{t("workspace.details")}</h2>
          <dl className="facts">
            <div>
              <dt>{t("overview.stat.cache")}</dt>
              <dd><a href={href({ page: "storage" })}>{cache.data ? bytes(cache.data.size_bytes) : "–"}</a></dd>
            </div>
            <div>
              <dt>{t("workspace.live")}</dt>
              <dd className="row" style={{ gap: 6, justifyContent: "flex-end" }}>
                <span className={`connection-dot ${live.connection}`} />
                {t(`workspace.connection.${live.connection}`)}
              </dd>
            </div>
            {live.lastUpdated && (
              <div>
                <dt>{t("workspace.updated")}</dt>
                <dd>{new Date(live.lastUpdated).toLocaleTimeString(locale)}</dd>
              </div>
            )}
          </dl>
          <ErrorBox error={cache.error} onRetry={cache.reload} />
          <div className="inspector-section"><h3>{t("overview.leaders.title")}</h3>
            <ErrorBox error={report.error} onRetry={report.reload} />
            {!report.data && !report.error && <Loading />}
            {report.data && leaders.length === 0 && <p className="small muted">{t("overview.leaders.none")}</p>}
            {leaders.map((row) => <a className="leader-row" key={row.run_id} href={href({ page: "compare", sceneId: row.scene_id, splitId: row.split_id })}>
              <strong>{row.approach_id}</strong><span className="small muted">{row.scene_id} / {row.split_id}</span><span className="small">Avg {fixed(row.avg_error, 4)} · PSNR {fixed(row.psnr)}</span>
            </a>)}
          </div>
        </aside>
      </div>
      {adding && <IngestDrawer onClose={() => setAdding(false)} />}
    </div>
  );
}
