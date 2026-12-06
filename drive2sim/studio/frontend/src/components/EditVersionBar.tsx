// Thanh phiên bản chỉnh actor của trang Xem 3D (L3, docs/drive2sim/L3_ACTOR_EDIT_PLAN.md mục 3, 5):
// chọn phiên bản (hoặc gói gốc), Lưu, Lưu thành bản mới, Nhân bản, So sánh, Xoá; chấm "chưa lưu";
// nháp tự lưu (debounce) qua PUT …/edits/draft và tự mở lại khi vào trang. Quay video từ trình duyệt:
// MediaRecorder trên canvas của viewer khi phát timeline, tải về .webm có edit_id trong tên kèm file
// JSON (edit_id, vân tay edit.json và gói, nội dung chỉnh sửa lúc quay).
// Mọi phiên bản đã lưu không sửa được: "Lưu" luôn tạo phiên bản mới, parent là phiên bản đang mở.
import { CircleDot, Copy, GitCompare, Save, SaveAll, Square, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, asApiError, del, post, seg, useApi, type ApiError } from "../api/client";
import type { ActorEdit, EditDetail, EditDraft, EditList, EditMetaItem } from "../api/types";
import { useI18n } from "../i18n";
import { diffEdits, emptyEdit, sameEdit, type ActorDiff } from "../viewer/actorEdit";
import { Confirm, ErrorBox, InfoTip, Note } from "./ui";

/** Chờ chừng này ms sau lần sửa cuối rồi mới tự lưu nháp. */
const DRAFT_DEBOUNCE_MS = 1000;
const RECORD_FPS = 30;

export interface EditVersionBarProps {
  runId: string;
  fingerprint: string;
  trackIds: string[];
  edit: ActorEdit;
  /** Thay nội dung đang chỉnh (mở phiên bản, khôi phục nháp). */
  onLoad: (edit: ActorEdit) => void;
  /** Canvas của viewer để quay video. */
  getCanvas: () => HTMLCanvasElement | null;
  setPlaying: (playing: boolean) => void;
  /** Ghi vào JSON kèm video: đường camera đang dùng. */
  cameraPath: string;
}

function download(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

export function EditVersionBar({ runId, fingerprint, trackIds, edit, onLoad, getCanvas, setPlaying, cameraPath }: EditVersionBarProps) {
  const { t } = useI18n();
  const base0 = () => emptyEdit(fingerprint, trackIds);
  const [listVersion, setListVersion] = useState(0);
  const versions = useApi<EditList>(`/api/runs/${seg(runId)}/edits?_=${listVersion}`);
  const reload = () => setListVersion((v) => v + 1);
  // Phiên bản đang mở (null: gói gốc) và nội dung đã lưu của nó, để biết còn thay đổi chưa lưu.
  const [base, setBase] = useState<string | null>(null);
  const [baseEdit, setBaseEdit] = useState<ActorEdit>(base0);
  const [name, setName] = useState("");
  const [ready, setReady] = useState(false);
  const [restored, setRestored] = useState(false);
  const [missing, setMissing] = useState<string[]>([]);
  const [error, setError] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);
  const [saveAs, setSaveAs] = useState<string | null>(null);
  const [confirm, setConfirm] = useState<{ kind: "open" | "delete"; target: string | null } | null>(null);
  const [compareId, setCompareId] = useState("");
  const [diff, setDiff] = useState<ActorDiff[] | null>(null);
  const [recording, setRecording] = useState(false);
  const recorder = useRef<MediaRecorder | null>(null);
  const draftQueue = useRef<Promise<unknown>>(Promise.resolve());
  const recordedSource = useRef<{ edit: ActorEdit; cameraPath: string; base: string | null } | null>(null);
  const unsaved = !sameEdit(edit, baseEdit);
  const items = versions.data?.items ?? [];
  const meta: EditMetaItem | undefined = items.find((item) => item.edit_id === base);
  const label = (item: EditMetaItem) => `${item.name || item.edit_id}${item.name ? ` · ${item.edit_id}` : ""}`;

  // Vào trang: khôi phục nháp nếu có và cùng gói, không thì bắt đầu từ gói gốc.
  useEffect(() => {
    let alive = true;
    setReady(false);
    (async () => {
      const result = await api<{ draft: EditDraft | null; fingerprint_ok: boolean | null }>(`/api/runs/${seg(runId)}/edits/draft`);
      if (!alive) return;
      if (result.draft && result.fingerprint_ok) {
        let saved = base0();
        if (result.draft.base) {
          saved = await api<EditDetail>(`/api/runs/${seg(runId)}/edits/${seg(result.draft.base)}`)
            .then((detail) => detail.edit)
            .catch(() => base0());
        }
        if (!alive) return;
        setBase(result.draft.base);
        setBaseEdit(saved);
        setName(result.draft.name);
        onLoad(result.draft.edit);
        setRestored(true);
      }
      setReady(true);
    })().catch((err) => alive && (setError(asApiError(err)), setReady(true)));
    return () => {
      alive = false;
    };
  }, [runId, fingerprint]);

  // Nháp tự lưu: còn thay đổi chưa lưu thì ghi sau 1 s không sửa; hết thay đổi thì xoá nháp.
  useEffect(() => {
    if (!ready) return;
    const timer = window.setTimeout(() => {
      const url = `/api/runs/${seg(runId)}/edits/draft`;
      // Giữ thứ tự PUT/DELETE: yêu cầu cũ chậm không ghi đè nháp mới.
      draftQueue.current = draftQueue.current.catch(() => undefined).then(() =>
        unsaved ? api(url, { method: "PUT", body: JSON.stringify({ base, name, edit }) }) : del(url)
      ).catch((err) => setError(asApiError(err)));
    }, DRAFT_DEBOUNCE_MS);
    return () => window.clearTimeout(timer);
  }, [edit, base, name, unsaved, ready, runId]);

  const run = async (work: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await work();
    } catch (err) {
      setError(asApiError(err));
    } finally {
      setBusy(false);
    }
  };
  const save = (label: string, content: ActorEdit, parent: string | null) =>
    run(async () => {
      const created = await post<EditMetaItem>(`/api/runs/${seg(runId)}/edits`, { name: label, parent, edit: content });
      setBase(created.edit_id);
      setBaseEdit(content);
      setName(label);
      onLoad(content);
      setRestored(false);
      setMissing([]);
      reload();
    });
  const open = (target: string | null) =>
    run(async () => {
      setDiff(null);
      setCompareId("");
      if (!target) {
        setBase(null);
        setBaseEdit(base0());
        setName("");
        setMissing([]);
        onLoad(base0());
        return;
      }
      const detail = await api<EditDetail>(`/api/runs/${seg(runId)}/edits/${seg(target)}`);
      setBase(target);
      setBaseEdit(detail.edit);
      setName(detail.meta.name);
      setMissing(detail.fingerprint_ok ? [] : detail.missing_tracks);
      onLoad(detail.edit);
      setRestored(false);
    });
  const remove = (target: string) =>
    run(async () => {
      await del(`/api/runs/${seg(runId)}/edits/${seg(target)}`);
      if (target === base) {
        // Nội dung vẫn giữ trên màn hình, thành thay đổi chưa lưu so với gói gốc.
        setBase(null);
        setBaseEdit(base0());
      }
      reload();
    });
  const compare = (target: string) =>
    run(async () => {
      setCompareId(target);
      if (!target) return setDiff(null);
      const detail = await api<EditDetail>(`/api/runs/${seg(runId)}/edits/${seg(target)}`);
      setDiff(diffEdits(edit, detail.edit));
    });

  const startRecording = () => {
    const canvas = getCanvas();
    if (!canvas || typeof MediaRecorder === "undefined") return setError(asApiError(t("viewer.edits.record_unsupported")));
    try {
    const type = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((mime) => MediaRecorder.isTypeSupported(mime)) ?? "";
    const stream = canvas.captureStream(RECORD_FPS);
    const chunks: Blob[] = [];
    let media: MediaRecorder;
    try {
      media = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
    } catch (err) {
      stream.getTracks().forEach((track) => track.stop());
      throw err;
    }
    const started = new Date();
    const snapshot = { base, meta, edit, unsaved };
    media.ondataavailable = (event) => event.data.size && chunks.push(event.data);
    recordedSource.current = { edit, cameraPath, base };
    media.onstop = () => {
      recorder.current = null;
      recordedSource.current = null;
      setRecording(false);
      stream.getTracks().forEach((track) => track.stop());
      const stamp = started.toISOString().replace(/[-:]/g, "").replace(/\..*/, "Z");
      const tag = snapshot.base ? `${snapshot.base}${snapshot.unsaved ? "-unsaved" : ""}` : snapshot.unsaved ? "draft" : "recording";
      const stem = `${runId}_${tag}_${stamp}`;
      download(new Blob(chunks, { type: "video/webm" }), `${stem}.webm`);
      const sidecar = {
        run_id: runId,
        edit_id: snapshot.base,
        edit_fingerprint: snapshot.unsaved ? null : (snapshot.meta?.edit_fingerprint ?? null),
        package_fingerprint: fingerprint,
        unsaved_changes: snapshot.unsaved,
        camera_path: cameraPath,
        fps: RECORD_FPS,
        mime_type: media.mimeType,
        started_utc: started.toISOString(),
        stopped_utc: new Date().toISOString(),
        edit: snapshot.edit,
      };
      download(new Blob([JSON.stringify(sidecar, null, 2)], { type: "application/json" }), `${stem}.json`);
    };
    media.onerror = () => {
      stream.getTracks().forEach((track) => track.stop());
      recorder.current = null;
      setRecording(false);
      setPlaying(false);
      setError(asApiError(t("viewer.edits.record_unsupported")));
    };
    try {
      media.start(1000);
    } catch (err) {
      stream.getTracks().forEach((track) => track.stop());
      throw err;
    }
    recorder.current = media;
    setRecording(true);
    setPlaying(true);
    } catch (err) {
      setError(asApiError(err));
    }
  };
  const stopRecording = () => {
    if (recorder.current && recorder.current.state !== "inactive") recorder.current.stop();
    recorder.current = null;
    setRecording(false);
    setPlaying(false);
  };
  // Đổi cảnh khi đang quay phải kết thúc clip trước; sidecar mô tả một nguồn duy nhất.
  useEffect(() => {
    const source = recordedSource.current;
    if (source && (source.edit !== edit || source.cameraPath !== cameraPath || source.base !== base)) stopRecording();
  }, [edit, cameraPath, base]);
  useEffect(() => () => {
    const media = recorder.current;
    if (media && media.state !== "inactive") media.stop();
  }, []);

  return (
    <div className="stack edit-bar" style={{ gap: 8 }}>
      <div className="field">
        <span>
          {t("viewer.edits.version")}
          {unsaved && <span className="unsaved-dot" title={t("viewer.edits.unsaved")} aria-label={t("viewer.edits.unsaved")} />}
          <InfoTip>{t("viewer.edits.hint")}</InfoTip>
        </span>
        <select
          value={base ?? ""}
          disabled={busy || !ready}
          aria-label={t("viewer.edits.version")}
          onChange={(e) => {
            const target = e.target.value || null;
            if (unsaved) setConfirm({ kind: "open", target });
            else void open(target);
          }}
        >
          <option value="">{t("viewer.edits.original")}</option>
          {items.map((item) => (
            <option key={item.edit_id} value={item.edit_id}>
              {label(item)}
              {item.fingerprint_ok ? "" : ` (${t("viewer.edits.other_package")})`}
            </option>
          ))}
        </select>
        {meta?.parent && (
          <span className="small muted">
            {t("viewer.edits.parent", { parent: meta.parent })}
            {meta.parent_missing && ` (${t("viewer.edits.parent_deleted")})`}
          </span>
        )}
      </div>
      {restored && <Note kind="info">{t("viewer.edits.restored")}</Note>}
      {missing.length > 0 && <Note kind="warn">{t("viewer.edits.missing", { tracks: missing.join(", ") })}</Note>}
      <div className="edit-primary-actions">
        <button className="btn sm primary" disabled={busy || !unsaved} onClick={() => void save(name, edit, base)} title={t("viewer.edits.save_hint")}>
          <Save size={14} />
          {t("viewer.edits.save")}
        </button>
        <button className="btn sm" disabled={busy} onClick={() => setSaveAs(saveAs === null ? name : null)} title={t("viewer.edits.save_as_hint")}>
          <SaveAll size={14} />
          {t("viewer.edits.save_as")}
        </button>
      </div>
      <details className="viewer-advanced edit-more-actions">
        <summary>{t("viewer.edits.more")}</summary>
        <div className="row wrap" style={{ gap: 6 }}>
        <button className="btn sm" disabled={busy || !base} onClick={() => void save(`${name || base} ${t("viewer.edits.copy_suffix")}`.trim(), baseEdit, base)} title={t("viewer.edits.duplicate_hint")}>
          <Copy size={14} />
          {t("viewer.edits.duplicate")}
        </button>
        <button className="btn sm ghost" disabled={busy || !base} onClick={() => base && setConfirm({ kind: "delete", target: base })} title={t("viewer.edits.delete")}>
          <Trash2 size={14} />
          {t("viewer.edits.delete")}
        </button>
        </div>
      </details>
      {saveAs !== null && (
        <form
          className="row"
          style={{ gap: 6 }}
          onSubmit={(e) => {
            e.preventDefault();
            void save(saveAs, edit, base).then(() => setSaveAs(null));
          }}
        >
          <input value={saveAs} maxLength={80} autoFocus placeholder={t("viewer.edits.name")} aria-label={t("viewer.edits.name")} onChange={(e) => setSaveAs(e.target.value)} />
          <button className="btn sm primary" type="submit" disabled={busy}>
            {t("viewer.edits.save")}
          </button>
        </form>
      )}
      <details className="viewer-advanced edit-compare">
        <summary>{t("viewer.edits.compare")}</summary>
      <div className="field">
        <span>
          <GitCompare size={14} /> {t("viewer.edits.compare")}
        </span>
        <select value={compareId} disabled={busy || !items.length} aria-label={t("viewer.edits.compare")} onChange={(e) => void compare(e.target.value)}>
          <option value="">{t("viewer.edits.compare_pick")}</option>
          {items.map((item) => (
            <option key={item.edit_id} value={item.edit_id}>
              {label(item)}
            </option>
          ))}
        </select>
        {diff && diff.length === 0 && <span className="small muted">{t("viewer.edits.diff_none")}</span>}
        {diff && diff.length > 0 && (
          <ul className="small edit-diff">
            {diff.map((item) => (
              <li key={item.track_id}>
                <b className="id">{item.track_id}</b>
                {item.state && ` ${t("viewer.edits.diff_state", { a: t(`viewer.edits.state.${item.state[0]}`), b: t(`viewer.edits.state.${item.state[1]}`) })}`}
                {item.keys && ` ${t("viewer.edits.diff_keys")}`}
              </li>
            ))}
          </ul>
        )}
      </div>
      </details>
      <div className="viewer-recording">
        <p className="small muted">{t("viewer.edits.record_format")}</p>
        {recording ? (
          <button className="btn sm danger" onClick={stopRecording}>
            <Square size={14} />
            {t("viewer.edits.record_stop")}
          </button>
        ) : (
          <button className="btn sm" onClick={startRecording} title={t("viewer.edits.record_hint")}>
            <CircleDot size={14} />
            {t("viewer.edits.record")}
          </button>
        )}
      </div>
      <ErrorBox error={error} />
      {confirm && (
        <Confirm
          title={t(confirm.kind === "delete" ? "viewer.edits.delete_title" : "viewer.edits.discard_title")}
          body={t(confirm.kind === "delete" ? "viewer.edits.delete_body" : "viewer.edits.discard_body")}
          items={confirm.kind === "delete" && confirm.target ? [confirm.target] : undefined}
          confirmLabel={t(confirm.kind === "delete" ? "viewer.edits.delete" : "viewer.edits.discard")}
          danger
          onConfirm={() => (confirm.kind === "delete" && confirm.target ? remove(confirm.target) : open(confirm.target))}
          onClose={() => setConfirm(null)}
        />
      )}
    </div>
  );
}
