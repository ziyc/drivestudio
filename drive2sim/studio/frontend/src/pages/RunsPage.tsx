// Mọi run, mới nhất trước: lọc theo trạng thái, cảnh và chữ; dòng đang chạy có thanh tiến độ trực
// tiếp; bấm vào dòng để xem nhanh ở cột phải, nhấp đúp để mở trang chi tiết.
import { BarChart3, Box, Cloud, PanelRightOpen, Play, RefreshCw, RotateCcw, Search, Square, Trash2, X, Zap } from "lucide-react";
import { useMemo, useState } from "react";
import { asApiError, del, post, seg, useApi } from "../api/client";
import type { List, Manifest } from "../api/types";
import { ago, Confirm, Empty, ErrorBox, Loading, optionsText, PageHead, Segmented, Status, useToast } from "../components/ui";
import { SceneThumb } from "../components/SceneThumb";
import { ConfigText, useApproaches } from "../components/ConfigText";
import { useI18n } from "../i18n";
import { useLive } from "../live";
import { go, href } from "../router";
import { runStatus, type RunItem } from "../runStatus";

// Bốn trạng thái cuối chỉ có ở run Kaggle chưa tải về (runStatus.ts); chỉ hiện khi có run.
const STATUSES = ["all", "running", "pending", "succeeded", "failed", "cancelled", "remote_done", "remote_failed", "remote_unknown", "not_pushed"] as const;
const REMOTE_ONLY = new Set(["remote_done", "remote_failed", "remote_unknown", "not_pushed"]);
type Filter = (typeof STATUSES)[number];

export function RunsPage({ sceneId = "", status = "all" }: { sceneId?: string; status?: string }) {
  const { t, locale } = useI18n();
  const live = useLive();
  const approaches = useApproaches();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const toast = useToast();
  const runs = useApi<List<RunItem>>(`/api/runs?_=${live.tick}`);
  const scenes = useApi<List<Manifest>>("/api/scenes");
  const [query, setQuery] = useState("");
  const [deleting, setDeleting] = useState<RunItem | null>(null);
  const filter = (STATUSES as readonly string[]).includes(status) ? (status as Filter) : "all";

  const nameOf = (run: RunItem) => approaches?.[run.approach.approach_id]?.name ?? run.approach.approach_id;
  const all = useMemo(
    () => (runs.data?.items ?? []).map((r) => ({ ...r, status: (live.statuses[r.run_id] ?? r.status) as RunItem["status"], shown: runStatus(r, live.statuses[r.run_id]) })),
    [runs.data, live.statuses],
  );
  // Lọc theo cảnh và từ khoá trước rồi mới đếm theo trạng thái, để số trên các tab trạng thái
  // khớp đúng với cảnh / từ khoá đang chọn.
  const tokens = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const scoped = useMemo(
    () =>
      all.filter((r) => {
        if (sceneId && r.scene_id !== sceneId) return false;
        if (!tokens.length) return true;
        const hay = [
          r.run_id,
          r.scene_id,
          r.split_id,
          r.approach.approach_id,
          nameOf(r),
          r.executor,
          r.approach.preset ?? "",
          optionsText(r.approach.options ?? {}),
          optionsText((r.train_params ?? {}) as Record<string, unknown>),
        ]
          .join(" ")
          .toLowerCase();
        return tokens.every((tok) => hay.includes(tok));
      }),
    [all, sceneId, tokens.join(" "), approaches],
  );
  const counts = Object.fromEntries(STATUSES.map((s) => [s, s === "all" ? scoped.length : scoped.filter((r) => r.shown === s).length]));
  const rows = filter === "all" ? scoped : scoped.filter((r) => r.shown === filter);
  const hasFilter = filter !== "all" || Boolean(sceneId) || tokens.length > 0;

  const selected = selectedId ? rows.find((run) => run.run_id === selectedId) : undefined;
  const toggleSelected = (runId: string) => setSelectedId((cur) => (cur === runId ? null : runId));
  const resetFilters = () => {
    setQuery("");
    go({ page: "runs" });
  };

  const act = async (label: string, path: string) => {
    try {
      await post(path);
      toast({ kind: "ok", title: label });
      runs.reload();
    } catch (err) {
      toast({ kind: "bad", title: label, detail: asApiError(err).message });
    }
  };

  return (
    <div className="page">
      <PageHead
        title={t("runs.page.title")}
        info={t("runs.page.lede")}
        actions={
          <>
            <button
              className="btn ghost"
              type="button"
              onClick={() => {
                runs.reload();
                scenes.reload();
                live.refreshJobs();
              }}
              disabled={runs.loading}
              title={t("common.action.refresh")}
            >
              <RefreshCw size={17} className={runs.loading ? "spin" : undefined} />
              {t("common.action.refresh")}
            </button>
            <a className="btn primary" href={href({ page: "new" })}>
              <Play size={19} />
              {t("nav.menu.new_run")}
            </a>
          </>
        }
      />
      <div className="runs-filters">
        <Segmented<Filter>
          label={t("runs.filter.status")}
          value={filter}
          onChange={(value) => go({ page: "runs", sceneId: sceneId || undefined, status: value === "all" ? undefined : value })}
          options={STATUSES.filter((s) => !REMOTE_ONLY.has(s) || counts[s] > 0 || s === filter).map((s) => ({ value: s, label: `${s === "all" ? t("runs.filter.all") : t(`common.status.${s}`)} ${counts[s]}` }))}
        />
        <div className="row wrap" style={{ gap: 10 }}>
          <select value={sceneId} onChange={(e) => go({ page: "runs", sceneId: e.target.value || undefined, status: filter === "all" ? undefined : filter })} aria-label={t("runs.table.scene")}>
            <option value="">{t("runs.filter.all_scenes")}</option>
            {(scenes.data?.items ?? []).map((m) => (
              <option key={m.scene_id}>{m.scene_id}</option>
            ))}
          </select>
          <label className="row grow" style={{ position: "relative", minWidth: 240, maxWidth: 440 }}>
            <Search size={16} style={{ position: "absolute", left: 11 }} className="faint" />
            <input type="search" value={query} onChange={(e) => setQuery(e.target.value)} placeholder={t("runs.filter.search")} style={{ paddingLeft: 34, width: "100%" }} />
          </label>
          {hasFilter && (
            <button type="button" className="btn ghost sm" onClick={resetFilters}>
              {t("runs.filter.reset")}
            </button>
          )}
        </div>
      </div>
      <ErrorBox error={runs.error} />
      <div className={selected ? "selection-layout" : undefined}>
      <section className="runs-table-card">
        {runs.data && all.length > 0 && (
          <div className="table-toolbar">
            <span className="small muted">
              {hasFilter ? t("runs.count.filtered", { shown: rows.length, total: all.length }) : t("runs.count.all", { total: all.length })}
            </span>
          </div>
        )}
        {!runs.data && !runs.error && <div className="panel-body" style={{ padding: 16 }}><Loading rows={6} /></div>}
        {runs.data && all.length === 0 && (
          <div style={{ padding: "0 16px" }}>
            <Empty title={t("runs.empty.title")} action={<a className="btn primary" href={href({ page: "new" })}>{t("nav.menu.new_run")}</a>}>
              <p>{t("runs.empty.text")}</p>
            </Empty>
          </div>
        )}
        {all.length > 0 && rows.length === 0 && (
          <div style={{ padding: "0 16px" }}>
            <Empty
              title={t("runs.empty.filtered")}
              action={
                <button className="btn" onClick={resetFilters}>
                  {t("runs.filter.reset")}
                </button>
              }
            />
          </div>
        )}
        {rows.length > 0 && (
          <div className="table-wrap">
            <table className="runs-table">
              <thead>
                <tr>
                  <th>{t("runs.table.run")}</th>
                  <th>{t("runs.table.scene")}</th>
                  <th>{t("runs.table.split")}</th>
                  {!selected && <th>{t("runs.table.options")}</th>}
                  <th>{t("runs.table.status")}</th>
                  {!selected && <th className="num">{t("runs.table.created")}</th>}
                  <th />
                </tr>
              </thead>
              <tbody>
                {rows.map((run) => {
                  const progress = live.progress[run.run_id];
                  const done = (run.stages ?? []).filter((s) => s.status === "succeeded").length;
                  const executorLabel = run.executor === "kaggle" ? "Kaggle" : run.executor === "colab" ? "Colab" : t("new.executor.local");
                  return (
                    <tr
                      key={run.run_id}
                      className="link-row"
                      tabIndex={0}
                      aria-selected={selected?.run_id === run.run_id}
                      onClick={() => toggleSelected(run.run_id)}
                      onDoubleClick={() => go({ page: "run", runId: run.run_id })}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          e.preventDefault();
                          if (e.shiftKey) go({ page: "run", runId: run.run_id });
                          else toggleSelected(run.run_id);
                        } else if (e.key === " ") {
                          e.preventDefault();
                          toggleSelected(run.run_id);
                        }
                      }}
                    >
                      <td>
                        <div className="row" style={{ gap: 6 }}>
                          <a className="run-name" href={href({ page: "run", runId: run.run_id })} onClick={(e) => e.stopPropagation()}>
                            {nameOf(run)}
                          </a>
                          {run.approach.quick && (
                            <span className="row" title={t("run.quick")} aria-label={t("run.quick")}>
                              <Zap size={14} className="warn-ink" />
                            </span>
                          )}
                          {run.executor !== "local" && (
                            <span className="row faint" title={executorLabel} aria-label={executorLabel}>
                              <Cloud size={14} />
                            </span>
                          )}
                        </div>
                        <span className="run-id" title={run.run_id}>{run.run_id}</span>
                      </td>
                      <td className="ellipsis runs-scene-col" title={run.scene_id}>
                        <a href={href({ page: "scene", sceneId: run.scene_id })} onClick={(e) => e.stopPropagation()}>
                          {run.scene_id}
                        </a>
                      </td>
                      <td className="ellipsis runs-split-col" title={run.split_id}>{run.split_id}</td>
                      {!selected && (
                        <td className="small muted runs-config-col">
                          <ConfigText approachId={run.approach.approach_id} options={run.approach.options ?? {}} preset={run.approach.preset} params={run.train_params} compact />
                        </td>
                      )}
                      <td className="runs-status-col">
                        <Status value={run.shown} />
                        {run.status === "running" && run.executor === "local" && (
                          <div className="progress" style={{ marginTop: 7 }} title={progress?.message}>
                            <i style={{ width: `${Math.round(((done + (progress?.fraction ?? 0)) / Math.max(1, (run.stages ?? []).length)) * 100)}%` }} />
                          </div>
                        )}
                      </td>
                      {!selected && <td className="num muted nowrap">{ago(run.created_utc ?? null, locale)}</td>}
                      <td className="actions" onClick={(e) => e.stopPropagation()}>
                        <span className="row-actions row" style={{ gap: 2, justifyContent: "flex-end" }}>
                          {!selected && (
                            <button
                              className="btn sm ghost icon"
                              title={t("workspace.details")}
                              aria-label={`${t("workspace.details")}: ${run.run_id}`}
                              onClick={() => toggleSelected(run.run_id)}
                            >
                              <PanelRightOpen size={15} />
                            </button>
                          )}
                          {(run.status === "running" || run.status === "pending") && run.executor === "local" && (
                            <button className="btn sm ghost icon" title={t("run.action.cancel")} aria-label={t("run.action.cancel")} onClick={() => act(t("run.toast.cancel_requested"), `/api/runs/${seg(run.run_id)}/cancel`)}>
                              <Square size={16} />
                            </button>
                          )}
                          {(run.status === "failed" || run.status === "cancelled") && run.executor === "local" && (
                            <button className="btn sm ghost icon" title={t("run.action.resume")} aria-label={t("run.action.resume")} onClick={() => act(t("run.toast.resumed"), `/api/runs/${seg(run.run_id)}/resume`)}>
                              <RotateCcw size={16} />
                            </button>
                          )}
                          {run.shown !== "running" && (
                            <button className="btn sm ghost icon" title={t("common.action.delete")} aria-label={t("common.action.delete")} onClick={() => setDeleting(run)}>
                              <Trash2 size={16} />
                            </button>
                          )}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
      {selected && <aside className="inspector">
        <div className="row" style={{ alignItems: "flex-start", gap: 8 }}>
          <div className="grow" style={{ minWidth: 0 }}>
            <h2 style={{ marginBottom: 4 }}>{nameOf(selected)}</h2>
            <span className="run-id">{selected.run_id}</span>
          </div>
          <button className="btn ghost icon sm" onClick={() => setSelectedId(null)} aria-label={t("workspace.close")} title={t("workspace.close")}>
            <X size={16} />
          </button>
        </div>
        <div className="inspector-thumb">
          <SceneThumb sceneId={selected.scene_id} />
        </div>
        <Status value={selected.shown} />
        <dl className="facts" style={{ marginTop: 12 }}>
          <div><dt>{t("runs.table.scene")}</dt><dd><a href={href({ page: "scene", sceneId: selected.scene_id })}>{selected.scene_id}</a></dd></div>
          <div><dt>{t("runs.table.split")}</dt><dd>{selected.split_id}</dd></div>
          <div><dt>{t("new.field.executor")}</dt><dd>{selected.executor}</dd></div>
          <div><dt>{t("runs.table.created")}</dt><dd>{ago(selected.created_utc ?? null, locale)}</dd></div>
        </dl>
        <div className="inspector-section"><ConfigText approachId={selected.approach.approach_id} options={selected.approach.options ?? {}} preset={selected.approach.preset} params={selected.train_params} /></div>
        <div className="inspector-section stack" style={{ gap: 8 }}>
          <a className="btn primary" style={{ width: "100%" }} href={href({ page: "run", runId: selected.run_id })}>{t("workspace.run.open")}</a>
          <div className="row wrap" style={{ gap: 8 }}>
            {selected.shown === "succeeded" && (
              <a className="btn sm grow" href={href({ page: "viewer", runId: selected.run_id })}>
                <Box size={15} />
                {t("run.action.view3d")}
              </a>
            )}
            <a className="btn sm grow" href={href({ page: "compare", sceneId: selected.scene_id, splitId: selected.split_id })}>
              <BarChart3 size={15} />
              {t("nav.menu.compare")}
            </a>
            {selected.shown !== "running" && (
              <button className="btn sm ghost icon danger" title={t("common.action.delete")} aria-label={t("common.action.delete")} onClick={() => setDeleting(selected)}>
                <Trash2 size={15} />
              </button>
            )}
          </div>
        </div>
      </aside>}
      </div>
      {deleting && (
        <Confirm
          title={t("run.delete.title", { run: deleting.run_id })}
          body={t("run.delete.body")}
          confirmLabel={t("common.action.delete")}
          danger
          onClose={() => setDeleting(null)}
          onConfirm={async () => {
            await del(`/api/runs/${seg(deleting.run_id)}`);
            toast({ kind: "ok", title: t("run.delete.done"), detail: deleting.run_id });
            if (selectedId === deleting.run_id) setSelectedId(null);
            runs.reload();
          }}
        />
      )}
    </div>
  );
}
