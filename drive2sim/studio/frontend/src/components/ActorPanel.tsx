// Bảng actor của trang Xem 3D (L3, docs/drive2sim/L3_ACTOR_EDIT_PLAN.md mục 5): danh sách actor của gói
// xem trước (lọc theo loại và theo khung đang xem), chọn actor, ẩn, xoá, đặt lại về bản ghi; với actor
// đang chọn: chế độ gizmo (dời, xoay), chế độ sửa ("cả quỹ đạo": một mốc; "điểm mốc": nhiều mốc) và
// danh sách điểm mốc (nhảy tới khung, xoá mốc).
// Trạng thái chỉnh sửa (ActorEdit) giữ ở trang; bảng chỉ hiển thị và gọi lại.
import { Crosshair, Eye, EyeOff, Search, RotateCcw, Trash2, Undo2, X } from "lucide-react";
import { useMemo, useState } from "react";
import type { ActorEdit, ActorItem } from "../api/types";
import { useI18n } from "../i18n";
import { InfoTip, Note, Segmented } from "./ui";

type KindFilter = "all" | ActorItem["kind"];
export type ActorState = "visible" | "hidden" | "deleted";
export type EditMode = "whole" | "keys";
export type GizmoMode = "translate" | "rotate";

export interface ActorPanelProps {
  actors: ActorItem[];
  edit: ActorEdit;
  /** Phiên bản gói, để báo gói 0.2 (chưa có boxes.json). */
  schemaVersion: string | null;
  selected: string | null;
  /** Track có mặt ở khung đang xem (theo pose đã áp chỉnh sửa, kể cả actor đang ẩn). */
  present: Set<string>;
  /** Track có điểm mốc không hợp lệ với gói (gói đã xuất lại): giữ bản ghi, báo lỗi. */
  errors: Record<string, string>;
  onSelect: (trackId: string | null) => void;
  onFocus: (trackId: string) => void;
  onState: (trackId: string, state: ActorState) => void;
  onReset: (trackId: string) => void;
  frame: number;
  mode: EditMode;
  gizmo: GizmoMode;
  /** Đang phát: tắt gizmo. */
  playing: boolean;
  onMode: (mode: EditMode) => void;
  onGizmo: (mode: GizmoMode) => void;
  onGoFrame: (frame: number) => void;
  onRemoveKey: (trackId: string, frame: number) => void;
}

export function ActorPanel(props: ActorPanelProps) {
  const { actors, edit, schemaVersion, selected, present, errors, onSelect, onState, onReset } = props;
  const { frame, mode, gizmo, playing, onMode, onGizmo, onGoFrame, onRemoveKey } = props;
  const { t } = useI18n();
  const [query, setQuery] = useState("");
  const [kind, setKind] = useState<KindFilter>("all");
  const [onlyPresent, setOnlyPresent] = useState(false);
  const stateOf = (id: string): ActorState => (edit.actors?.[id]?.state as ActorState | undefined) ?? "visible";
  const shown = useMemo(
    () => actors.filter((actor) => (kind === "all" || actor.kind === kind) && (!onlyPresent || present.has(actor.track_id)) && `${actor.track_id} ${actor.label ?? ""} ${actor.node}`.toLowerCase().includes(query.trim().toLowerCase())),
    [actors, kind, onlyPresent, present, query],
  );
  const counts = useMemo(() => {
    const out: Record<string, number> = { all: actors.length, rigid: 0, human: 0, box_only: 0 };
    for (const actor of actors) out[actor.kind] += 1;
    return out;
  }, [actors]);
  const current = actors.find((actor) => actor.track_id === selected) ?? null;
  const legacy = !!schemaVersion && /\/0\.[0-2]$/.test(schemaVersion);

  return (
    <div className="stack actor-panel" style={{ gap: 12 }}>
      <p className="small muted">
        {t("viewer.actors.lede")}
        <InfoTip>{t("viewer.actors.limits")}</InfoTip>
      </p>
      {legacy && <Note kind="info">{t("viewer.actors.legacy")}</Note>}
      <label className="viewer-search">
        <Search size={15} aria-hidden="true" />
        <input type="search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder={t("viewer.actors.search")} aria-label={t("viewer.actors.search")} />
      </label>
      <Segmented<KindFilter>
        label={t("viewer.actors.filter")}
        value={kind}
        onChange={setKind}
        options={(["all", "rigid", "human", "box_only"] as KindFilter[]).map((value) => ({
          value,
          label: `${t(`viewer.actors.filter.${value}`)} ${counts[value]}`,
          disabled: value !== "all" && counts[value] === 0,
        }))}
      />
      <label className="row small" style={{ gap: 6 }}>
        <input type="checkbox" checked={onlyPresent} onChange={(e) => setOnlyPresent(e.target.checked)} />
        {t("viewer.actors.only_present")}
      </label>
      <p className="small muted">{t("viewer.actors.shown", { count: shown.length, total: actors.length })}</p>
      <ul className="actor-list" aria-label={t("viewer.actors.list")}>
        {shown.map((actor) => {
          const state = stateOf(actor.track_id);
          const moved = (edit.actors?.[actor.track_id]?.keys ?? []).length > 0;
          return (
            <li key={actor.track_id} className={`actor-row${selected === actor.track_id ? " active" : ""}${state !== "visible" ? ` ${state}` : ""}`}>
              <button
                type="button"
                className="actor-pick"
                aria-pressed={selected === actor.track_id}
                onClick={() => onSelect(selected === actor.track_id ? null : actor.track_id)}
                title={t("viewer.actors.select_hint")}
              >
                <b className="id ellipsis">{actor.track_id}</b>
                <span className="small muted ellipsis">
                  {actor.label ?? t(`viewer.actors.kind.${actor.kind}`)}
                  {" · "}
                  {actor.frames ? t("viewer.actors.frames", { first: actor.frames[0], last: actor.frames[1] }) : t("viewer.actors.frames_unknown")}
                  {state !== "visible" && ` · ${t(`viewer.actors.state.${state}`)}`}
                  {moved && ` · ${t("viewer.actors.moved")}`}
                  {errors[actor.track_id] && ` · ${t("viewer.actors.invalid")}`}
                </span>
              </button>
              <button
                type="button"
                className="btn icon sm ghost"
                disabled={state === "deleted"}
                onClick={() => onState(actor.track_id, state === "hidden" ? "visible" : "hidden")}
                aria-label={t(state === "hidden" ? "viewer.actors.show" : "viewer.actors.hide")}
                title={t(state === "hidden" ? "viewer.actors.show" : "viewer.actors.hide")}
              >
                {state === "hidden" ? <EyeOff size={15} /> : <Eye size={15} />}
              </button>
              <button
                type="button"
                className="btn icon sm ghost"
                onClick={() => onState(actor.track_id, state === "deleted" ? "visible" : "deleted")}
                aria-label={t(state === "deleted" ? "viewer.actors.restore" : "viewer.actors.delete")}
                title={t(state === "deleted" ? "viewer.actors.restore" : "viewer.actors.delete")}
              >
                {state === "deleted" ? <Undo2 size={15} /> : <Trash2 size={15} />}
              </button>
            </li>
          );
        })}
        {shown.length === 0 && <li className="small muted">{t("viewer.actors.empty")}</li>}
      </ul>
      {current && (
        <div className="actor-detail stack" style={{ gap: 8 }}>
          <div className="row wrap" style={{ gap: 8, justifyContent: "space-between" }}>
            <b className="id">{current.track_id}</b>
            <button className="btn sm" disabled={!present.has(current.track_id) || stateOf(current.track_id) !== "visible"} onClick={() => props.onFocus(current.track_id)} title={t("viewer.actors.focus")}><Crosshair size={14} />{t("viewer.actors.focus")}</button>
            <button className="btn sm ghost" onClick={() => onReset(current.track_id)} disabled={!edit.actors?.[current.track_id]} title={t("viewer.actors.reset_hint")}>
              <RotateCcw size={14} />
              {t("viewer.actors.reset")}
            </button>
          </div>
          <span className="small muted">
            {current.label ?? t(`viewer.actors.kind.${current.kind}`)} · {current.node}
            {current.size && ` · ${current.size.map((v) => v.toFixed(1)).join(" × ")} m`}
          </span>
          {!current.editable && <Note kind="info">{t("viewer.actors.box_only")}</Note>}
          {errors[current.track_id] && <Note kind="warn">{t("viewer.actors.invalid_hint", { error: errors[current.track_id] })}</Note>}
          {current.editable && stateOf(current.track_id) === "visible" && (
            <>
              <div className="field">
                <span>
                  {t("viewer.actors.mode")}
                  <InfoTip>{t("viewer.actors.mode_hint")}</InfoTip>
                </span>
                <Segmented<EditMode>
                  label={t("viewer.actors.mode")}
                  value={mode}
                  onChange={onMode}
                  options={[
                    { value: "whole", label: t("viewer.actors.mode.whole") },
                    { value: "keys", label: t("viewer.actors.mode.keys") },
                  ]}
                />
                <Segmented<GizmoMode>
                  label={t("viewer.actors.gizmo")}
                  value={gizmo}
                  onChange={onGizmo}
                  options={[
                    { value: "translate", label: t("viewer.actors.gizmo.translate") },
                    { value: "rotate", label: t("viewer.actors.gizmo.rotate") },
                  ]}
                />
              </div>
              {playing ? (
                <span className="small muted">{t("viewer.actors.paused_hint")}</span>
              ) : !present.has(current.track_id) ? (
                <Note kind="info">
                  {t("viewer.actors.absent", { frame })}
                  {current.frames && <button className="btn sm" onClick={() => onGoFrame(current.frames![0])}>{t("viewer.actors.first_frame")}</button>}
                </Note>
              ) : (
                <span className="small muted">{t(mode === "whole" ? "viewer.actors.drag_whole" : "viewer.actors.drag_keys", { frame })}</span>
              )}
              <div className="stack" style={{ gap: 4 }}>
                <b className="small">{t("viewer.actors.keys", { count: (edit.actors?.[current.track_id]?.keys ?? []).length })}</b>
                <ul className="actor-keys">
                  {(edit.actors?.[current.track_id]?.keys ?? []).map((key) => (
                    <li key={key.frame} className={key.frame === frame ? "current" : undefined}>
                      <button className="btn sm ghost" onClick={() => onGoFrame(key.frame)} title={t("viewer.actors.key_go")}>
                        {t("viewer.actors.key", { frame: key.frame })}
                      </button>
                      <span className="small muted id">
                        {key.T[3].toFixed(1)}, {key.T[7].toFixed(1)}, {key.T[11].toFixed(1)}
                      </span>
                      <button className="btn icon sm ghost" onClick={() => onRemoveKey(current.track_id, key.frame)} aria-label={t("viewer.actors.key_remove")} title={t("viewer.actors.key_remove")}>
                        <X size={14} />
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
