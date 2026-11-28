// Hộp "Lưu thành benchmark" của trang So sánh: ghi các run đang xem thành một nhóm của
// benchmarks/<tên>.yaml (POST /api/benchmarks/{name}/entries, CONTRACTS mục 6.5, 11.1).
// - Một nhóm cùng cảnh và split: chọn split (khi trang đang xem mọi split), rồi chọn run.
// - Chọn file có sẵn hoặc đặt tên mới; nhóm cùng track, ô, cảnh, split trong file thì bị thay.
// - Track A bắt buộc chọn ô (A-LB, A-L, A-0); track B, C không có ô.
import { useMemo, useState } from "react";
import { post, seg, useApi } from "../api/client";
import type { List, ReportRow } from "../api/types";
import { Confirm, useToast } from "./ui";
import { useI18n } from "../i18n";
import { go } from "../router";

const NAME_RE = /^[A-Za-z0-9_][A-Za-z0-9_.-]*$/;
const TRACKS = ["A", "B", "C"] as const;
const CELLS = ["A-LB", "A-L", "A-0"] as const;
const NEW_FILE = "";

interface SaveResult {
  name: string;
  path: string;
  replaced: boolean;
  entries: number;
}

export function SaveBenchmarkDialog({
  sceneId,
  splitId,
  rows,
  onClose,
}: {
  sceneId: string;
  /** Split đang chọn trên trang So sánh; rỗng khi đang xem mọi split. */
  splitId: string;
  /** Các run so được đang hiện trên trang (đã lọc theo cảnh). */
  rows: ReportRow[];
  onClose: () => void;
}) {
  const { t } = useI18n();
  const toast = useToast();
  const files = useApi<List<{ name: string }>>("/api/benchmarks");
  const splits = useMemo(() => [...new Set(rows.map((r) => r.split_id))].sort(), [rows]);
  const [split, setSplit] = useState(splitId || splits[0] || "");
  const splitRows = rows.filter((r) => r.split_id === split);
  const [unchecked, setUnchecked] = useState<Set<string>>(new Set());
  const chosen = splitRows.filter((r) => !unchecked.has(r.run_id)).map((r) => r.run_id);
  const [file, setFile] = useState(NEW_FILE);
  const [newName, setNewName] = useState("");
  const [track, setTrack] = useState<(typeof TRACKS)[number]>("A");
  const [cell, setCell] = useState<(typeof CELLS)[number]>("A-LB");
  const name = file === NEW_FILE ? newName.trim() : file;
  const nameOk = NAME_RE.test(name);

  const toggle = (runId: string) =>
    setUnchecked((prev) => {
      const next = new Set(prev);
      if (next.has(runId)) next.delete(runId);
      else next.add(runId);
      return next;
    });

  const submit = async () => {
    if (!nameOk) throw new Error(t("compare.save.bad_name"));
    if (chosen.length === 0) throw new Error(t("compare.save.no_runs"));
    const entry = { bench_track: track, ...(track === "A" ? { cell } : {}), scene_id: sceneId, split_id: split, runs: chosen };
    const result = await post<SaveResult>(`/api/benchmarks/${seg(name)}/entries`, entry);
    toast({
      kind: "ok",
      title: t(result.replaced ? "compare.save.replaced" : "compare.save.added", { name: result.name }),
      detail: result.path,
    });
    go({ page: "benchmark", name: result.name });
  };

  return (
    <Confirm
      title={t("compare.save.title")}
      confirmLabel={t("compare.save.confirm")}
      onConfirm={submit}
      onClose={onClose}
      body={
        <div className="stack" style={{ gap: 12 }}>
          <span className="small muted">{t("compare.save.hint")}</span>
          <div className="grid-2" style={{ gap: 10 }}>
            <label className="field">
              <span>{t("compare.save.file")}</span>
              <select value={file} onChange={(e) => setFile(e.target.value)}>
                <option value={NEW_FILE}>{t("compare.save.new_file")}</option>
                {(files.data?.items ?? []).map((item) => (
                  <option key={item.name} value={item.name}>
                    {item.name}
                  </option>
                ))}
              </select>
            </label>
            {file === NEW_FILE && (
              <label className="field">
                <span>{t("compare.save.name")}</span>
                <input type="text" value={newName} placeholder="week05" onChange={(e) => setNewName(e.target.value)} aria-invalid={newName !== "" && !nameOk} />
              </label>
            )}
            <label className="field">
              <span>{t("compare.save.track")}</span>
              <select value={track} onChange={(e) => setTrack(e.target.value as (typeof TRACKS)[number])}>
                {TRACKS.map((value) => (
                  <option key={value} value={value}>
                    {t(`compare.save.track_${value}`)}
                  </option>
                ))}
              </select>
            </label>
            {track === "A" && (
              <label className="field">
                <span>{t("compare.save.cell")}</span>
                <select value={cell} onChange={(e) => setCell(e.target.value as (typeof CELLS)[number])}>
                  {CELLS.map((value) => (
                    <option key={value} value={value}>
                      {t(`compare.save.cell_${value}`)}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {!splitId && (
              <label className="field">
                <span>{t("compare.field.split")}</span>
                <select value={split} onChange={(e) => setSplit(e.target.value)}>
                  {splits.map((id) => (
                    <option key={id}>{id}</option>
                  ))}
                </select>
              </label>
            )}
          </div>
          <fieldset className="stack" style={{ gap: 4 }}>
            <legend className="small">{t("compare.save.runs", { count: chosen.length })}</legend>
            {splitRows.map((r) => (
              <label key={r.run_id} className="row" style={{ gap: 8 }}>
                <input type="checkbox" checked={!unchecked.has(r.run_id)} onChange={() => toggle(r.run_id)} />
                <span className="mono small">{r.run_id}</span>
                <span className="faint small">{r.approach_id}</span>
              </label>
            ))}
          </fieldset>
        </div>
      }
    />
  );
}
