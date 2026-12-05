// Hộp "Lưu thành benchmark" của trang So sánh: ghi các run đang xem vào benchmarks/<tên>.yaml
// (CONTRACTS mục 6.5, 11.1). Hai loại:
// - Nhóm (POST /api/benchmarks/{name}/entries): các run cùng cảnh và split, được xếp hạng. Chọn
//   split (khi trang đang xem mọi split), track, ô (track A) và từng run; nhóm cùng track, ô, cảnh,
//   split trong file thì bị thay.
// - Study (POST /api/benchmarks/{name}/studies): chuỗi run chỉ khác nhau một yếu tố, có thể khác
//   split. Chọn loại (scalability, sensitivity), biến, đơn vị, từng run và giá trị của biến; biến
//   quãng đường, số camera, độ lệch calibration để trống thì engine tự đọc từ run. Study cùng tên
//   trong file thì bị thay.
import { useMemo, useState } from "react";
import { post, seg, useApi } from "../api/client";
import type { List, ReportRow } from "../api/types";
import { Confirm, Segmented, useToast } from "./ui";
import { useI18n } from "../i18n";
import { go } from "../router";

const NAME_RE = /^[A-Za-z0-9_][A-Za-z0-9_.-]*$/;
const STUDY_NAME_RE = /^[a-z0-9][a-z0-9_.-]*$/;
const VARIABLE_RE = /^[a-z][a-z0-9_]*$/;
const TRACKS = ["A", "B", "C"] as const;
const CELLS = ["A-LB", "A-L", "A-0"] as const;
// Biến engine tự đọc từ run (STUDY_AUTO_VARIABLES ở core/schema.py), kèm đơn vị mặc định.
const AUTO_VARIABLES: Record<string, string> = { distance_m: "m", num_cameras: "", calib_rot_deg: "°", calib_trans_m: "m" };
const OTHER_VARIABLE = "__other__";
const NEW_FILE = "";

interface SaveResult {
  name: string;
  path: string;
  replaced: boolean;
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
  const [mode, setMode] = useState<"group" | "study">("group");
  const splits = useMemo(() => [...new Set(rows.map((r) => r.split_id))].sort(), [rows]);
  const [split, setSplit] = useState(splitId || splits[0] || "");
  // Nhóm: run của một split. Study: mọi run đang hiện (có thể khác split).
  const candidates = mode === "group" ? rows.filter((r) => r.split_id === split) : rows;
  const [unchecked, setUnchecked] = useState<Set<string>>(new Set());
  const chosen = candidates.filter((r) => !unchecked.has(r.run_id));
  const [file, setFile] = useState(NEW_FILE);
  const [newName, setNewName] = useState("");
  const [track, setTrack] = useState<(typeof TRACKS)[number]>("A");
  const [cell, setCell] = useState<(typeof CELLS)[number]>("A-LB");
  const [studyName, setStudyName] = useState("");
  const [kind, setKind] = useState<"scalability" | "sensitivity">("scalability");
  const [variableChoice, setVariableChoice] = useState("distance_m");
  const [otherVariable, setOtherVariable] = useState("");
  const [unit, setUnit] = useState("m");
  const [values, setValues] = useState<Record<string, string>>({});
  const name = file === NEW_FILE ? newName.trim() : file;
  const variable = variableChoice === OTHER_VARIABLE ? otherVariable.trim() : variableChoice;
  const auto = variable in AUTO_VARIABLES;

  const toggle = (runId: string) =>
    setUnchecked((prev) => {
      const next = new Set(prev);
      if (next.has(runId)) next.delete(runId);
      else next.add(runId);
      return next;
    });
  const chooseVariable = (value: string) => {
    setVariableChoice(value);
    if (value in AUTO_VARIABLES) setUnit(AUTO_VARIABLES[value]);
  };

  const submit = async () => {
    if (!NAME_RE.test(name)) throw new Error(t("compare.save.bad_name"));
    if (mode === "group") {
      if (chosen.length === 0) throw new Error(t("compare.save.no_runs"));
      const entry = { bench_track: track, ...(track === "A" ? { cell } : {}), scene_id: sceneId, split_id: split, runs: chosen.map((r) => r.run_id) };
      const result = await post<SaveResult>(`/api/benchmarks/${seg(name)}/entries`, entry);
      toast({ kind: "ok", title: t(result.replaced ? "compare.save.replaced" : "compare.save.added", { name: result.name }), detail: result.path });
      go({ page: "benchmark", name: result.name });
      return;
    }
    if (!STUDY_NAME_RE.test(studyName.trim())) throw new Error(t("compare.study.bad_name"));
    if (!VARIABLE_RE.test(variable)) throw new Error(t("compare.study.bad_variable"));
    if (chosen.length < 2) throw new Error(t("compare.study.two_runs"));
    const points = chosen.map((r) => {
      const raw = (values[r.run_id] ?? "").trim();
      if (raw === "") {
        if (!auto) throw new Error(t("compare.study.need_value", { run: r.run_id }));
        return { run: r.run_id };
      }
      const value = Number(raw);
      if (!Number.isFinite(value)) throw new Error(t("compare.study.need_value", { run: r.run_id }));
      return { run: r.run_id, value };
    });
    const study = { name: studyName.trim(), kind, variable, ...(unit.trim() ? { unit: unit.trim() } : {}), points };
    const result = await post<SaveResult>(`/api/benchmarks/${seg(name)}/studies`, study);
    toast({ kind: "ok", title: t(result.replaced ? "compare.study.replaced" : "compare.study.added", { name: result.name }), detail: result.path });
    go({ page: "benchmark", name: result.name });
  };

  return (
    <Confirm
      title={t(mode === "group" ? "compare.save.title" : "compare.study.title")}
      confirmLabel={t("compare.save.confirm")}
      onConfirm={submit}
      onClose={onClose}
      body={
        <div className="stack" style={{ gap: 12 }}>
          <Segmented<"group" | "study">
            label={t("compare.save.mode")}
            value={mode}
            onChange={setMode}
            options={[
              { value: "group", label: t("compare.save.mode_group") },
              { value: "study", label: t("compare.save.mode_study") },
            ]}
          />
          <span className="small muted">{t(mode === "group" ? "compare.save.hint" : "compare.study.hint")}</span>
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
                <input type="text" value={newName} placeholder="week05" onChange={(e) => setNewName(e.target.value)} aria-invalid={newName !== "" && !NAME_RE.test(newName.trim())} />
              </label>
            )}
            {mode === "group" && (
              <>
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
              </>
            )}
            {mode === "study" && (
              <>
                <label className="field">
                  <span>{t("compare.study.name")}</span>
                  <input type="text" value={studyName} placeholder="do-dai-duong-omnire" onChange={(e) => setStudyName(e.target.value)} aria-invalid={studyName !== "" && !STUDY_NAME_RE.test(studyName.trim())} />
                </label>
                <label className="field">
                  <span>{t("compare.study.kind")}</span>
                  <select value={kind} onChange={(e) => setKind(e.target.value as "scalability" | "sensitivity")}>
                    <option value="scalability">{t("benchmark.study.kind.scalability")}</option>
                    <option value="sensitivity">{t("benchmark.study.kind.sensitivity")}</option>
                  </select>
                </label>
                <label className="field">
                  <span>{t("compare.study.variable")}</span>
                  <select value={variableChoice} onChange={(e) => chooseVariable(e.target.value)}>
                    {Object.keys(AUTO_VARIABLES).map((key) => (
                      <option key={key} value={key}>
                        {t(`compare.study.var.${key}`)}
                      </option>
                    ))}
                    <option value={OTHER_VARIABLE}>{t("compare.study.var.other")}</option>
                  </select>
                </label>
                {variableChoice === OTHER_VARIABLE && (
                  <label className="field">
                    <span>{t("compare.study.variable_name")}</span>
                    <input type="text" value={otherVariable} placeholder="train_iters" onChange={(e) => setOtherVariable(e.target.value)} aria-invalid={otherVariable !== "" && !VARIABLE_RE.test(otherVariable.trim())} />
                  </label>
                )}
                <label className="field">
                  <span>{t("compare.study.unit")}</span>
                  <input type="text" value={unit} maxLength={16} onChange={(e) => setUnit(e.target.value)} />
                </label>
              </>
            )}
          </div>
          <fieldset className="stack" style={{ gap: 4 }}>
            <legend className="small">{t("compare.save.runs", { count: chosen.length })}</legend>
            {mode === "study" && <span className="small faint">{t(auto ? "compare.study.values_auto" : "compare.study.values_manual")}</span>}
            {candidates.map((r) => (
              <label key={r.run_id} className="row" style={{ gap: 8 }}>
                <input type="checkbox" checked={!unchecked.has(r.run_id)} onChange={() => toggle(r.run_id)} />
                <span className="mono small">{r.run_id}</span>
                <span className="faint small">
                  {r.approach_id}
                  {mode === "study" ? ` · ${r.split_id}` : ""}
                </span>
                {mode === "study" && (
                  <input
                    type="text"
                    inputMode="decimal"
                    style={{ width: 90, marginLeft: "auto" }}
                    placeholder={auto ? t("compare.study.auto") : variable || "value"}
                    value={values[r.run_id] ?? ""}
                    disabled={unchecked.has(r.run_id)}
                    onChange={(e) => setValues((prev) => ({ ...prev, [r.run_id]: e.target.value }))}
                    aria-label={t("compare.study.value_for", { run: r.run_id })}
                  />
                )}
              </label>
            ))}
          </fieldset>
        </div>
      }
    />
  );
}
