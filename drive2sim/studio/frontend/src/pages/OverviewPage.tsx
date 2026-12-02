// Không gian làm việc: ưu tiên run cần chú ý, công việc đang chạy và kết quả gần đây.
// Inspector chỉ dùng thông tin workspace, cache và việc nền thật từ API.
import { Cloud, Play, Plus, Zap } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useApi } from "../api/client";
import type { CacheList, List, Manifest, ReportRow } from "../api/types";
import { useApproaches } from "../components/ConfigText";
import { IngestDrawer } from "../components/IngestDrawer";
import { SceneThumb } from "../components/SceneThumb";
import { ago, bytes, Empty, ErrorBox, fixed, Loading, Note, PageHead, Panel, Status } from "../components/ui";
import { useI18n } from "../i18n";
import { isComparable } from "../metrics";
import { useLive } from "../live";
import { go, href } from "../router";
import { runStatus, type RunItem } from "../runStatus";
import { SceneCard } from "./ScenesPage";

export function OverviewPage() {
  const { t, locale } = useI18n();
  const live = useLive();
  const approaches = useApproaches();
  const runs = useApi<List<RunItem>>(`/api/runs?_=${live.tick}`);
  const scenes = useApi<List<Manifest>>(`/api/scenes?_=${live.tick}`);
  const report = useApi<List<ReportRow>>(`/api/report?_=${live.tick}`);
  const [cacheUrl, setCacheUrl] = useState("/api/cache");
  useEffect(() => {
    if (live.tick) setCacheUrl(`/api/cache?_=${live.tick}`);
  }, [live.tick]);
  useEffect(() => {
    if (live.manualRefresh) setCacheUrl(`/api/cache?refresh=1&_=${live.manualRefresh}`);
  }, [live.manualRefresh]);
  const cache = useApi<CacheList>(cacheUrl);
  const [adding, setAdding] = useState(false);
  const all = runs.data?.items ?? [];
  const statusOf = (run: RunItem) => runStatus(run, live.statuses[run.run_id]);
  const executorLabel = (executor: string) => (executor === "kaggle" ? "Kaggle" : executor === "colab" ? "Colab" : t("new.executor.local"));
  const runningRuns = all.filter((run) => statusOf(run) === "running");
  const pendingRuns = all.filter((run) => statusOf(run) === "pending");
  const active = [...runningRuns, ...pendingRuns];
  const attention = all.filter((run) => ["failed", "remote_done", "remote_failed", "remote_unknown", "not_pushed"].includes(statusOf(run)));
  const attentionBreakdown = useMemo(() => {
    const failed = attention.filter((r) => statusOf(r) === "failed").length;
    const remote = attention.filter((r) => ["remote_done", "remote_failed", "remote_unknown"].includes(statusOf(r))).length;
    const notPushed = attention.filter((r) => statusOf(r) === "not_pushed").length;
    const parts: string[] = [];
    if (failed) parts.push(t("overview.attention.failed", { count: failed }));
    if (remote) parts.push(t("overview.attention.remote", { count: remote }));
    if (notPushed) parts.push(t("overview.attention.not_pushed", { count: notPushed }));
    return parts.join(" · ");
  }, [attention, live.statuses, t]);
  const approachName = (approachId: string) => approaches?.[approachId]?.name ?? approachId;
  const nameOf = (run: RunItem) => approachName(run.approach.approach_id);
  const leaders = useMemo(() => {
    const best = new Map<string, ReportRow>();
    for (const row of report.data?.items ?? []) {
      if (row.avg_error == null || !isComparable(row)) continue;
      const key = `${row.scene_id}/${row.split_id}`;
      if ((best.get(key)?.avg_error ?? Infinity) > row.avg_error) best.set(key, row);
    }
    return [...best.values()].slice(0, 5);
  }, [report.data]);
  const primaryAttentionStatus = attention[0] ? statusOf(attention[0]) : undefined;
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
          <span className="label">{t("overview.stat.running")}</span>
          <span className="value">{runs.data ? runningRuns.length : "–"}</span>
        </a>
        {pendingRuns.length > 0 && (
          <a className="stat stat-link" href={href({ page: "runs", status: "pending" })}>
            <span className="label">{t("overview.stat.pending")}</span>
            <span className="value">{pendingRuns.length}</span>
          </a>
        )}
      </div>
      <div className="workspace-grid">
        <div className="workspace-main">
          <ErrorBox error={runs.error} onRetry={runs.reload} />
          {attention.length > 0 && (
            <Note
              kind="warn"
              title={t("workspace.attention")}
              actions={
                <>
                  <a className="btn ghost sm" href={href({ page: "runs", status: primaryAttentionStatus })}>{t("overview.attention.view_all")}</a>
                  <a className="btn sm" href={href({ page: "run", runId: attention[0].run_id })}>{t("workspace.run.open")}</a>
                </>
              }
            >
              {t("workspace.attention.detail", { count: attention.length })}
              {attentionBreakdown ? ` (${attentionBreakdown})` : ""}
            </Note>
          )}
          <Panel title={t("overview.active.title")} flush>
            {!runs.data && !runs.error && <Loading />}
            {runs.data && active.length === 0 && <Empty title={t("overview.active.none")} action={<a className="btn" href={href({ page: "new" })}>{t("nav.menu.new_run")}</a>} />}
            {active.map((run) => {
              const shown = statusOf(run);
              const progress = live.progress[run.run_id];
              const done = (run.stages ?? []).filter((stage) => stage.status === "succeeded").length;
              const fraction = (done + (progress?.fraction ?? 0)) / Math.max(1, (run.stages ?? []).length);
              const indeterminate = shown === "running" && progress?.fraction == null;
              return <a className="work-item" key={run.run_id} href={href({ page: "run", runId: run.run_id })}>
                <div className="work-thumb"><SceneThumb sceneId={run.scene_id} /></div>
                <div className="work-description">
                  <div className="work-title"><strong>{nameOf(run)}</strong><Status value={shown} /></div>
                  <div className="small muted">{run.scene_id} · {run.split_id} · {executorLabel(run.executor)}</div>
                  <div className="small muted">{progress ? `${progress.stage_id ?? ""} ${progress.message}` : t("overview.active.stages", { done, total: (run.stages ?? []).length })}</div>
                  <div className={`progress${indeterminate ? " indeterminate" : ""}`}><i style={{ width: `${Math.min(100, fraction * 100)}%` }} /></div>
                </div>
              </a>;
            })}
          </Panel>
          <Panel title={t("overview.recent.title")} tools={<a className="btn ghost sm" href={href({ page: "runs" })}>{t("overview.recent.all")}</a>} flush>
            {runs.data && all.length === 0 && <Empty title={t("runs.empty.title")} />}
            {all.length > 0 && <div className="table-wrap"><table className="overview-recent-table"><thead><tr>
              <th>{t("runs.table.run")}</th><th>{t("runs.table.scene")}</th><th>{t("runs.table.status")}</th><th className="num">{t("runs.table.created")}</th>
            </tr></thead><tbody>{all.slice(0, 8).map((run) => <tr key={run.run_id} className="link-row" onClick={() => go({ page: "run", runId: run.run_id })}>
              <td>
                <div className="row" style={{ gap: 6 }}>
                  <a className="run-name" href={href({ page: "run", runId: run.run_id })} onClick={(e) => e.stopPropagation()}>{nameOf(run)}</a>
                  {run.approach.quick && <span className="row" title={t("run.quick")}><Zap size={13} className="warn-ink" /></span>}
                  {run.executor !== "local" && <span className="row faint" title={executorLabel(run.executor)}><Cloud size={13} /></span>}
                </div>
                <span className="run-id" title={run.run_id}>{run.run_id}</span>
              </td>
              <td>
                <a href={href({ page: "scene", sceneId: run.scene_id })} onClick={(e) => e.stopPropagation()}>{run.scene_id}</a>
                <div className="small muted">{run.split_id}</div>
              </td>
              <td><Status value={statusOf(run)} /></td>
              <td className="num muted nowrap">{ago(run.created_utc ?? null, locale)}</td>
            </tr>)}</tbody></table></div>}
          </Panel>
          <ErrorBox error={scenes.error} onRetry={scenes.reload} />
          {(scenes.data?.items.length ?? 0) > 0 && <Panel title={t("nav.menu.scenes")} tools={<a className="btn ghost sm" href={href({ page: "scenes" })}>{t("overview.scenes.all")}</a>}>
            <div className="cards overview-scene-cards">{scenes.data!.items.slice(0, 4).map((manifest) => <SceneCard key={manifest.scene_id} manifest={manifest} />)}</div>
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
              <div className="row" style={{ justifyContent: "space-between", gap: 8 }}>
                <strong>{approachName(row.approach_id)}</strong>
                <span className="small dense">PSNR {fixed(row.psnr)} dB</span>
              </div>
              <span className="small muted ellipsis" title={`${row.scene_id} / ${row.split_id}`}>{row.scene_id} / {row.split_id}</span>
              <span className="small faint">Avg {fixed(row.avg_error, 4)}</span>
            </a>)}
          </div>
        </aside>
      </div>
      {adding && <IngestDrawer onClose={() => setAdding(false)} />}
    </div>
  );
}
