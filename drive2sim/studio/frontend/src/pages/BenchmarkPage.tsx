// Benchmark: xếp hạng các run trong từng nhóm của một file benchmarks/<tên>.yaml (CONTRACTS mục 6.5).
// - Chọn file định nghĩa ở trên; kết quả do `GET /api/benchmarks/<tên>` dựng, giống `d2s benchmark`.
// - Mỗi nhóm (track, ô, cảnh, split) là một bảng xếp theo Avg; hàng đầu là người thắng, kèm bước đã
//   quyết định (Avg, R2, R3, thời gian train). Run ngang run tốt nhất đánh dấu ≈.
// - Cột "chưa đo" là dấu –; R3 "n/a" khi method không xuất được .ply (khác chưa đo); R3 kèm † khi
//   .ply chưa phải nền tĩnh (PVG, DeformableGS), lúc đó R3 không phân xử. Export gap ở tooltip.
// - Cột chi phí mỗi 100 m, ATE chỉ hiện ở track B; PSNR pinhole và fisheye chỉ hiện khi có số.
// - Mỗi nhóm có link mở trang So sánh với đúng cảnh, split và các run của nhóm (biểu đồ, video).
// - Study (scalability, sensitivity): bảng metric theo biến và ba đường PSNR, VRAM, thời gian
//   train; giá trị đọc từ run có dấu *; cảnh báo khi các điểm khác nhau ở thứ khác ngoài biến.
import { BarChart3, RefreshCw, Trophy } from "lucide-react";
import type { ReactNode } from "react";
import { useApi } from "../api/client";
import type { BenchmarkGroup, BenchmarkResult, BenchmarkRunRow, StudyResult } from "../api/generated/benchresult";
import { ChunkedResults } from "../components/ChunkedResults";
import { useApproaches } from "../components/ConfigText";
import { LineChart, type Point } from "../components/charts";
import type { List } from "../api/types";
import { duration, Empty, ErrorBox, fixed, InfoTip, Loading, Note, PageHead, Panel } from "../components/ui";
import { useI18n } from "../i18n";
import { go, href } from "../router";

interface Definition {
  name: string;
}

/** Tên dễ hiểu cho từng track benchmark thay cho mã chữ A/B/C. */
export function benchmarkTrackLabel(t: (key: string, vars?: Record<string, string | number>) => string, track: string): string {
  const key = `benchmark.track.${track}`;
  const label = t(key);
  return label === key ? t("benchmark.group.track", { track }) : label;
}

/** Tên dễ hiểu cho cấu hình dữ liệu đầu vào của Track A thay cho mã A-LB/A-L/A-0. */
function benchmarkCellLabel(t: (key: string) => string, cell: string): string {
  const key = `benchmark.cell.${cell}`;
  const label = t(key);
  return label === key ? cell : label;
}

/** Khung cảnh báo chuẩn cho nhóm/study/benchmark: đồng nhất bố cục tiêu đề + nội dung như Tổng quan. */
function WarningNote({ warnings }: { warnings?: string[] }) {
  const { t } = useI18n();
  const list = warnings ?? [];
  if (list.length === 0) return null;
  const title = list.length > 1 ? `${t("benchmark.warnings.title")} (${list.length})` : t("benchmark.warnings.title");
  return (
    <Note kind="warn" title={title}>
      {list.length === 1 ? (
        list[0]
      ) : (
        <ul>
          {list.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      )}
    </Note>
  );
}

/** Số đoạn hỏng của một run: "0", hoặc "pinhole 1 · mắt cá 2" khi có hai nhóm; "–" khi chưa đo. */
function segmentsText(row: BenchmarkRunRow, t: (key: string) => string): string {
  if (!row.frames_measured) return "–";
  const entries = Object.entries(row.bad_segments ?? {});
  if (entries.length === 0) return "0";
  if (entries.length === 1 && entries[0][0] === "all") return String(entries[0][1].length);
  return entries.map(([group, list]) => `${t(`benchmark.camera.${group}`)} ${list.length}`).join(" · ");
}

function GroupTable({ group, approachName }: { group: BenchmarkGroup; approachName: (id: string) => string }) {
  const { t } = useI18n();
  const rows = group.rows;
  const trackB = group.bench_track === "B";
  // Chỉ tách cột PSNR pinhole / mắt cá khi nhóm thực sự có cả hai loại ống kính; nếu chỉ có một loại
  // thì số trùng y hệt cột PSNR chung và cột còn lại toàn dấu –.
  const hasCameraGroups = rows.some((r) => r.psnr_pinhole != null) && rows.some((r) => r.psnr_fisheye != null);
  const hasAte = rows.some((r) => r.ate_rmse_m != null);
  const winner = rows.find((r) => r.run_id === group.winner_run_id);
  const trackTitle = benchmarkTrackLabel(t, group.bench_track);
  const cellTitle = group.cell ? benchmarkCellLabel(t, group.cell) : null;
  const title = cellTitle ? `${trackTitle} · ${cellTitle}` : trackTitle;

  const headers: { label: string; hint?: string; num?: boolean }[] = [
    { label: "#", num: true },
    { label: t("runs.table.run") },
    { label: t("benchmark.col.psnr"), hint: t("benchmark.hint.psnr"), num: true },
    { label: t("benchmark.col.avg"), hint: t("benchmark.hint.avg"), num: true },
    ...(hasCameraGroups
      ? [
          { label: t("benchmark.col.pinhole"), hint: t("benchmark.hint.camera_group"), num: true },
          { label: t("benchmark.col.fisheye"), hint: t("benchmark.hint.camera_group"), num: true },
        ]
      : []),
    { label: t("benchmark.col.shifted"), hint: t("benchmark.hint.r2"), num: true },
    { label: t("benchmark.col.ply_psnr"), hint: t("benchmark.hint.r3"), num: true },
    { label: t("benchmark.col.depth"), hint: t("benchmark.hint.depth"), num: true },
    { label: t("benchmark.col.segments"), hint: t("benchmark.hint.segments"), num: true },
    ...(trackB
      ? [
          { label: t("benchmark.col.distance"), num: true },
          { label: t("benchmark.col.train_100m"), hint: t("benchmark.hint.per_100m"), num: true },
          { label: t("benchmark.col.ply_100m"), hint: t("benchmark.hint.per_100m"), num: true },
        ]
      : []),
    ...(hasAte ? [{ label: t("benchmark.col.ate"), hint: t("benchmark.hint.ate"), num: true }] : []),
    { label: t("benchmark.col.train"), hint: t("benchmark.hint.train"), num: true },
    { label: "GPU" },
  ];

  const cell = (value: number | null | undefined, digits = 2): ReactNode =>
    value == null ? <span className="faint">–</span> : fixed(value, digits);

  return (
    <div className="benchmark-card">
      <Panel
        title={title}
        sub={`${group.scene_id} · ${group.split_id}`}
        info={t("benchmark.group.info")}
        tools={
          rows.length > 0 ? (
            <a
              className="btn sm"
              href={href({ page: "compare", sceneId: group.scene_id, splitId: group.split_id, runIds: rows.map((r) => r.run_id) })}
              title={t("benchmark.group.compare_help")}
            >
              <BarChart3 size={15} />
              {t("benchmark.group.compare")}
            </a>
          ) : undefined
        }
      >
        <div className="stack" style={{ gap: 12 }}>
          {(winner || rows.length > 0) && (
            <div className="row wrap" style={{ gap: 10, alignItems: "center" }}>
              {winner ? (
                <span className="row wrap" style={{ gap: 6, alignItems: "center" }}>
                  <Trophy size={16} className="warn-ink" />
                  <span>{t("benchmark.group.winner")}:</span>
                  <a href={href({ page: "run", runId: winner.run_id })}>
                    <b>{approachName(winner.approach_id)}</b>
                  </a>
                  <span className="run-id" style={{ margin: 0 }}>{winner.run_id}</span>
                  {group.decided_by && <span className="tag info">{t(`benchmark.decided.${group.decided_by}`)}</span>}
                </span>
              ) : (
                <span className="faint small">{t("benchmark.group.no_winner")}</span>
              )}
            </div>
          )}
          <WarningNote warnings={group.warnings} />
          {rows.length > 0 && (
            <div className="table-wrap">
              <table className="benchmark-table">
                <thead>
                  <tr>
                    {headers.map((h) => (
                      <th key={h.label} className={h.num ? "num" : undefined}>
                        <span className="th-metric">
                          {h.label}
                          {h.hint && <InfoTip>{h.hint}</InfoTip>}
                        </span>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => {
                    const isWinner = row.run_id === group.winner_run_id;
                    return (
                      <tr key={row.run_id} className={isWinner ? "is-winner" : undefined}>
                        <td className="num nowrap">
                          {row.rank}
                          {row.tied_with_best && row.rank > 1 && (
                            <span title={t("benchmark.tied")} aria-label={t("benchmark.tied")}>
                              {" "}
                              ≈
                            </span>
                          )}
                        </td>
                        <td className="nowrap">
                          <a href={href({ page: "run", runId: row.run_id })} className={`run-name${isWinner ? " strong" : ""}`}>
                            {approachName(row.approach_id)}
                          </a>
                          <span className="run-id" title={row.run_id}>{row.run_id}</span>
                        </td>
                        <td className="num">{isWinner ? <strong>{cell(row.psnr)}</strong> : cell(row.psnr)}</td>
                        <td className="num">{cell(row.avg_error, 4)}</td>
                        {hasCameraGroups && (
                          <>
                            <td className="num">{cell(row.psnr_pinhole)}</td>
                            <td className="num">{cell(row.psnr_fisheye)}</td>
                          </>
                        )}
                        <td className="num" title={(row.shift_cameras ?? []).join(", ") || undefined}>
                          {cell(row.shift_psnr_cc)}
                        </td>
                        <td className="num">
                          {row.export_applicable ? (
                            <span title={row.export_gap_db != null ? `${t("benchmark.gap")}: ${fixed(row.export_gap_db, 2)} dB` : undefined}>
                              {cell(row.ply_psnr)}
                              {row.export_static === false && (
                                <span className="faint" title={t("benchmark.not_static")}> †</span>
                              )}
                            </span>
                          ) : (
                            <span className="faint" title={t("benchmark.not_applicable")}>n/a</span>
                          )}
                        </td>
                        <td className="num">{cell(row.depth?.abs_rel, 3)}</td>
                        <td className="num nowrap">{segmentsText(row, t)}</td>
                        {trackB && (
                          <>
                            <td className="num">{cell(row.distance_m, 0)}</td>
                            <td className="num">{cell(row.train_s_per_100m, 0)}</td>
                            <td className="num">{cell(row.ply_mb_per_100m, 1)}</td>
                          </>
                        )}
                        {hasAte && <td className="num">{cell(row.ate_rmse_m, 2)}</td>}
                        <td className="num nowrap">{duration(row.train_time_s)}</td>
                        <td className="nowrap">{row.gpu ?? <span className="faint">–</span>}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </Panel>
    </div>
  );
}

function StudyPanel({ study, approachName }: { study: StudyResult; approachName: (id: string) => string }) {
  const { t } = useI18n();
  const unit = study.unit ? ` (${study.unit})` : "";
  const xLabel = `${study.variable}${unit}`;
  const scalability = study.kind === "scalability";
  const series = (pick: (row: BenchmarkRunRow) => number | null | undefined): Point[] =>
    study.points.flatMap((p) => {
      const y = pick(p.row);
      return y == null ? [] : [{ x: p.value, y, label: p.row.run_id }];
    });
  const charts = [
    { key: "psnr", title: "PSNR (dB)", points: series((r) => r.psnr) },
    { key: "vram", title: t("benchmark.study.vram"), points: series((r) => (r.peak_vram_mb == null ? null : r.peak_vram_mb / 1024)) },
    { key: "time", title: t("benchmark.study.train_min"), points: series((r) => (r.train_time_s == null ? null : r.train_time_s / 60)) },
    // Đường cần ít nhất hai giá trị khác nhau của biến; mọi điểm cùng giá trị thì chỉ xem bảng.
  ].filter((c) => new Set(c.points.map((p) => p.x)).size >= 2);
  const cell = (value: number | null | undefined, digits = 2): ReactNode =>
    value == null ? <span className="faint">–</span> : fixed(value, digits);

  return (
    <div className="benchmark-card">
      <Panel title={`${t(`benchmark.study.kind.${study.kind}`)} · ${study.name}`} sub={t("benchmark.study.sub", { variable: xLabel, count: study.points.length })} info={t("benchmark.study.info")}>
        <div className="stack" style={{ gap: 12 }}>
          <WarningNote warnings={study.warnings} />
          {study.points.length > 0 && (
            <div className="table-wrap">
              <table className="benchmark-table">
                <thead>
                  <tr>
                    <th className="num">{xLabel}</th>
                    <th>{t("runs.table.run")}</th>
                    <th>{t("benchmark.col.approach")}</th>
                    <th className="num">PSNR ↑</th>
                    <th className="num">SSIM ↑</th>
                    <th className="num">LPIPS ↓</th>
                    <th className="num">{t("benchmark.col.train")}</th>
                    <th className="num">VRAM</th>
                    <th className="num">{t("benchmark.study.ply_gaussians")}</th>
                    <th className="num">.ply MB</th>
                    {scalability && <th className="num">{t("benchmark.col.train_100m")}</th>}
                    <th>GPU</th>
                  </tr>
                </thead>
                <tbody>
                  {study.points.map((p) => (
                    <tr key={p.row.run_id}>
                      <td className="num">
                        {p.value}
                        {p.value_source === "run" && <span className="faint" title={t("benchmark.study.from_run")}>*</span>}
                      </td>
                      <td className="nowrap">
                        <a href={href({ page: "run", runId: p.row.run_id })}>{p.row.run_id}</a>
                      </td>
                      <td className="nowrap">{approachName(p.row.approach_id)}</td>
                      <td className="num">{cell(p.row.psnr)}</td>
                      <td className="num">{cell(p.row.ssim, 3)}</td>
                      <td className="num">{cell(p.row.lpips, 3)}</td>
                      <td className="num nowrap">{duration(p.row.train_time_s)}</td>
                      <td className="num nowrap">{p.row.peak_vram_mb == null ? <span className="faint">–</span> : `${fixed(p.row.peak_vram_mb / 1024, 1)} GB`}</td>
                      <td className="num">{p.row.ply_gaussians == null ? <span className="faint">–</span> : p.row.ply_gaussians.toLocaleString()}</td>
                      <td className="num">{cell(p.row.ply_size_mb, 1)}</td>
                      {scalability && <td className="num">{cell(p.row.train_s_per_100m, 0)}</td>}
                      <td className="nowrap">{p.row.gpu ?? <span className="faint">–</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {charts.length > 0 && (
            <div className="grid-2">
              {charts.map((c) => (
                <figure key={c.key} className="stack" style={{ gap: 4 }}>
                  <figcaption className="small muted">{c.title}</figcaption>
                  <LineChart points={c.points} label={`${c.title} · ${xLabel}`} xLabel={xLabel} />
                </figure>
              ))}
            </div>
          )}
        </div>
      </Panel>
    </div>
  );
}

export function BenchmarkPage({ name }: { name?: string }) {
  const { t } = useI18n();
  const approaches = useApproaches();
  const approachName = (id: string) => approaches?.[id]?.name ?? id;
  const list = useApi<List<Definition>>("/api/benchmarks");
  const names = (list.data?.items ?? []).map((item) => item.name);
  // Chưa chọn thì mở file đầu tiên; URL ghi tên đã chọn để tải lại vẫn giữ.
  const current = name ?? names[0];
  const result = useApi<BenchmarkResult>(current ? `/api/benchmarks/${encodeURIComponent(current)}` : null);

  return (
    <div className="page">
      <PageHead
        title={t("benchmark.page.title")}
        info={t("benchmark.page.lede")}
        actions={
          <button
            className="btn ghost"
            type="button"
            onClick={() => {
              list.reload();
              result.reload();
            }}
            disabled={list.loading || result.loading}
            title={t("common.action.refresh")}
          >
            <RefreshCw size={17} className={list.loading || result.loading ? "spin" : undefined} />
            {t("common.action.refresh")}
          </button>
        }
      />
      <ErrorBox error={list.error} />
      {!list.data && !list.error && <Loading rows={3} />}
      {list.data && names.length === 0 && (
        <section className="panel">
          <Empty title={t("benchmark.empty.title")}>
            <p>{t("benchmark.empty.text")}</p>
          </Empty>
        </section>
      )}
      {names.length > 0 && (
        <div className="benchmark-toolbar">
          <label className="field">
            <span>{t("benchmark.field.file")}</span>
            <select value={current ?? ""} onChange={(e) => go({ page: "benchmark", name: e.target.value })}>
              {names.map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </label>
          {result.data && (
            <div className="benchmark-meta row wrap" style={{ gap: 10 }}>
              <span className="small">
                {t("benchmark.threshold")}: <b>{fixed(result.data.tie_threshold_db, 2)} dB</b>{" "}
                <span className="tag">{t(`benchmark.threshold.${result.data.tie_threshold_source}`)}</span>
              </span>
              <span className="small muted">
                {[
                  result.data.groups.length > 0 ? t("benchmark.summary.groups", { count: result.data.groups.length }) : null,
                  (result.data.chunked?.length ?? 0) > 0 ? t("benchmark.summary.chunked", { count: result.data.chunked!.length }) : null,
                  (result.data.studies?.length ?? 0) > 0 ? t("benchmark.summary.studies", { count: result.data.studies!.length }) : null,
                ]
                  .filter(Boolean)
                  .join(" · ")}
              </span>
            </div>
          )}
        </div>
      )}
      <ErrorBox error={result.error} />
      {current && !result.data && !result.error && <Loading rows={4} />}
      {result.data && (
        <>
          <div className="benchmark-rules">
            <b>{t("benchmark.rules.label")}:</b>{" "}
            <span>{t("benchmark.rules.text", { threshold: fixed(result.data.tie_threshold_db, 2) })}</span>
          </div>
          <WarningNote warnings={result.data.warnings} />
          {result.data.groups.map((group, index) => (
            <GroupTable key={`${group.bench_track}-${group.cell}-${group.scene_id}-${group.split_id}-${index}`} group={group} approachName={approachName} />
          ))}
          {(result.data.chunked ?? []).map((group, index) => (
            <div key={`${group.scene_id}-${index}`} className="benchmark-card">
              <ChunkedResults group={group} />
            </div>
          ))}
          {(result.data.studies ?? []).map((study) => (
            <StudyPanel key={study.name} study={study} approachName={approachName} />
          ))}
        </>
      )}
    </div>
  );
}
