// Hộp thoại "Render quỹ đạo mới" và danh sách các lần render L2 của một run (CONTRACTS mục 8.1,
// 11.1; SPEC mục 8E). Lựa chọn lần trước của hộp thoại lưu ở localStorage khoá ``d2s.novel.settings``.
import { Download, Film, Play, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { asApiError, del, post, seg, useApi } from "../api/client";
import type { List, NovelRenderItem, SceneDetail } from "../api/types";
import { useI18n } from "../i18n";
import { ago, Confirm, Empty, Note, useToast } from "./ui";

const NOVEL_SETTINGS_KEY = "d2s.novel.settings";

export interface NovelSettings {
  name: string;
  camera: string;
  shift_right_m: number;
  shift_up_m: number;
  yaw_deg: number;
  pitch_deg: number;
  model: "" | "opencv_pinhole" | "opencv_fisheye" | "ftheta";
  fov_deg: string;
  width: string;
  height: string;
  frame_start: string;
  frame_end: string;
  fps: number;
  preset: "" | "chase";
  fixer: boolean;
  fixer_mode: "full" | "holes";
  fixer_dtype: "auto" | "bf16" | "fp16" | "fp32";
}

const NOVEL_DEFAULTS: NovelSettings = {
  name: "",
  camera: "",
  shift_right_m: 0,
  shift_up_m: 0,
  yaw_deg: 0,
  pitch_deg: 0,
  model: "",
  fov_deg: "",
  width: "",
  height: "",
  frame_start: "",
  frame_end: "",
  fps: 10,
  preset: "",
  fixer: false,
  fixer_mode: "full",
  fixer_dtype: "auto",
};

function loadNovelSettings(): NovelSettings {
  try {
    return { ...NOVEL_DEFAULTS, ...JSON.parse(localStorage.getItem(NOVEL_SETTINGS_KEY) ?? "{}") };
  } catch {
    return NOVEL_DEFAULTS;
  }
}

function saveNovelSettings(settings: NovelSettings): void {
  try {
    localStorage.setItem(NOVEL_SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // Trình duyệt khoá localStorage: bỏ qua.
  }
}

function parseOptionalNumber(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : null;
}

/** Tóm tắt ngắn các tham số dời/xoay và camera của một lần render. */
function summarizeParams(item: NovelRenderItem, t: (key: string, vars?: Record<string, string | number>) => string): string {
  const parts: string[] = [];
  if (item.camera) parts.push(item.camera);
  const p = item.params ?? {};
  if (p.preset === "chase") parts.push(t("run.novel.summary.chase"));
  const shiftR = Number(p.shift_right_m ?? 0);
  const shiftU = Number(p.shift_up_m ?? 0);
  const yaw = Number(p.yaw_deg ?? 0);
  const pitch = Number(p.pitch_deg ?? 0);
  if (shiftR !== 0) parts.push(t("run.novel.summary.shift_right", { m: shiftR }));
  if (shiftU !== 0) parts.push(t("run.novel.summary.shift_up", { m: shiftU }));
  if (yaw !== 0) parts.push(t("run.novel.summary.yaw", { deg: yaw }));
  if (pitch !== 0) parts.push(t("run.novel.summary.pitch", { deg: pitch }));
  parts.push(item.model);
  parts.push(`${item.width}×${item.height}`);
  parts.push(t("run.novel.summary.frames", { count: item.num_frames }));
  if (item.render_ms_mean > 0) parts.push(`${item.render_ms_mean.toFixed(1)} ms`);
  const groundHole = item.coverage?.ground_hole_frac;
  if (groundHole !== null && groundHole !== undefined) {
    parts.push(
      t("run.novel.summary.ground_hole", {
        hole: (groundHole * 100).toFixed(1),
        thin: ((item.coverage?.ground_thin_frac ?? 0) * 100).toFixed(1),
      }),
    );
  }
  if (item.fixer) parts.push(t("run.novel.summary.fixer", { mode: item.fixer.mode, dtype: item.fixer.dtype }));
  return parts.join(" · ");
}

export function NovelRenderDialog({
  runId,
  sceneId,
  splitId,
  renderer,
  onClose,
  onSubmitted,
}: {
  runId: string;
  sceneId: string;
  splitId: string;
  renderer: string;
  onClose: () => void;
  onSubmitted: () => void;
}) {
  const { t } = useI18n();
  const toast = useToast();
  const scene = useApi<SceneDetail>(`/api/scenes/${seg(sceneId)}`);
  const [form, setFormState] = useState<NovelSettings>(() => loadNovelSettings());
  const setForm = (patch: Partial<NovelSettings>) => {
    setFormState((prev) => {
      const next = { ...prev, ...patch };
      saveNovelSettings(next);
      return next;
    });
  };

  const splitCameras =
    scene.data?.split_cameras?.[splitId] ??
    scene.data?.manifest.cameras.map((c) => c.camera_id) ??
    [];
  const selectedCamera =
    form.camera && splitCameras.includes(form.camera) ? form.camera : (splitCameras[0] ?? "");
  const is3dgs = renderer === "3dgs" || renderer === "default" || !renderer;

  const isChase = form.preset === "chase";

  const buildPayload = () => {
    const params: Record<string, unknown> = {
      fps: Math.max(1, Math.min(60, Number(form.fps) || 10)),
    };
    if (isChase) {
      // Pose chase do server dựng từ camera nguồn; offset dời, xoay phải bằng 0.
      params.preset = "chase";
    } else {
      params.shift_right_m = Number(form.shift_right_m) || 0;
      params.shift_up_m = Number(form.shift_up_m) || 0;
      params.yaw_deg = Number(form.yaw_deg) || 0;
      params.pitch_deg = Number(form.pitch_deg) || 0;
    }
    if (form.fixer) {
      params.fixer = true;
      params.fixer_mode = form.fixer_mode;
      params.fixer_dtype = form.fixer_dtype;
    }
    if (selectedCamera) params.camera = selectedCamera;
    if (form.model && !isChase) {
      params.model = form.model;
      const fov = parseOptionalNumber(form.fov_deg);
      if (fov !== null) params.fov_deg = fov;
    }
    const w = parseOptionalNumber(form.width);
    const h = parseOptionalNumber(form.height);
    if (w !== null) params.width = Math.round(w);
    if (h !== null) params.height = Math.round(h);
    const fs = parseOptionalNumber(form.frame_start);
    const fe = parseOptionalNumber(form.frame_end);
    if (fs !== null && fe !== null) params.frames = [Math.round(fs), Math.round(fe)];
    return { name: form.name.trim(), params };
  };

  return (
    <Confirm
      title={t("run.novel.title")}
      body={
        <div className="stack" style={{ gap: 12 }}>
          <p className="small muted">{t("run.novel.blur_hint")}</p>
          <div className="grid-2" style={{ gap: 10 }}>
            <label className="field">
              <span>{t("run.novel.name")}</span>
              <input
                type="text"
                maxLength={80}
                placeholder={t("run.novel.name_placeholder")}
                value={form.name}
                onChange={(e) => setForm({ name: e.target.value })}
              />
            </label>
            <label className="field">
              <span>{t("run.novel.camera")}</span>
              <select value={selectedCamera} onChange={(e) => setForm({ camera: e.target.value })}>
                {splitCameras.length === 0 ? (
                  <option value="">{t("run.novel.camera_default")}</option>
                ) : (
                  splitCameras.map((cid) => (
                    <option key={cid} value={cid}>
                      {cid}
                    </option>
                  ))
                )}
              </select>
            </label>
          </div>
          <label className="field">
            <span>{t("run.novel.preset")}</span>
            <select
              value={form.preset}
              onChange={(e) => setForm({ preset: e.target.value as NovelSettings["preset"] })}
            >
              <option value="">{t("run.novel.preset.offset")}</option>
              <option value="chase">{t("run.novel.preset.chase")}</option>
            </select>
          </label>
          {isChase && <p className="small muted">{t("run.novel.preset.chase_hint")}</p>}
          {!isChase && (
          <div className="grid-2" style={{ gap: 10 }}>
            <label className="field">
              <span>{t("run.novel.shift_right")}</span>
              <input
                type="number"
                min={-20}
                max={20}
                step={0.5}
                value={form.shift_right_m}
                onChange={(e) => setForm({ shift_right_m: Number(e.target.value) || 0 })}
              />
            </label>
            <label className="field">
              <span>{t("run.novel.shift_up")}</span>
              <input
                type="number"
                min={-10}
                max={10}
                step={0.5}
                value={form.shift_up_m}
                onChange={(e) => setForm({ shift_up_m: Number(e.target.value) || 0 })}
              />
            </label>
            <label className="field">
              <span>{t("run.novel.yaw")}</span>
              <input
                type="number"
                min={-180}
                max={180}
                step={5}
                value={form.yaw_deg}
                onChange={(e) => setForm({ yaw_deg: Number(e.target.value) || 0 })}
              />
            </label>
            <label className="field">
              <span>{t("run.novel.pitch")}</span>
              <input
                type="number"
                min={-89}
                max={89}
                step={5}
                value={form.pitch_deg}
                onChange={(e) => setForm({ pitch_deg: Number(e.target.value) || 0 })}
              />
            </label>
          </div>
          )}
          {!isChase && (
          <div className="grid-2" style={{ gap: 10 }}>
            <label className="field">
              <span>{t("run.novel.model")}</span>
              <select
                value={form.model}
                onChange={(e) => setForm({ model: e.target.value as NovelSettings["model"] })}
              >
                <option value="">{t("run.novel.model.keep")}</option>
                <option value="opencv_pinhole">{t("run.novel.model.opencv_pinhole")}</option>
                <option value="opencv_fisheye" disabled={is3dgs}>
                  {t("run.novel.model.opencv_fisheye")}
                  {is3dgs ? ` (${t("run.novel.model.need_ut_geer")})` : ""}
                </option>
                <option value="ftheta" disabled={is3dgs}>
                  {t("run.novel.model.ftheta")}
                  {is3dgs ? ` (${t("run.novel.model.need_ut_geer")})` : ""}
                </option>
              </select>
            </label>
            {form.model !== "" && (
              <label className="field">
                <span>{t("run.novel.fov")}</span>
                <input
                  type="number"
                  min={1}
                  max={180}
                  step={5}
                  placeholder="90"
                  value={form.fov_deg}
                  onChange={(e) => setForm({ fov_deg: e.target.value })}
                />
              </label>
            )}
          </div>
          )}
          <div className="grid-2" style={{ gap: 10 }}>
            <label className="field">
              <span>{t("run.novel.width")}</span>
              <input
                type="number"
                min={64}
                max={3840}
                step={16}
                placeholder={t("run.novel.keep_original")}
                value={form.width}
                onChange={(e) => setForm({ width: e.target.value })}
              />
            </label>
            <label className="field">
              <span>{t("run.novel.height")}</span>
              <input
                type="number"
                min={64}
                max={2160}
                step={16}
                placeholder={t("run.novel.keep_original")}
                value={form.height}
                onChange={(e) => setForm({ height: e.target.value })}
              />
            </label>
            <label className="field">
              <span>{t("run.novel.frame_start")}</span>
              <input
                type="number"
                min={0}
                step={1}
                placeholder="0"
                value={form.frame_start}
                onChange={(e) => setForm({ frame_start: e.target.value })}
              />
            </label>
            <label className="field">
              <span>{t("run.novel.frame_end")}</span>
              <input
                type="number"
                min={0}
                step={1}
                placeholder={t("run.novel.all_frames")}
                value={form.frame_end}
                onChange={(e) => setForm({ frame_end: e.target.value })}
              />
            </label>
          </div>
          <label className="field">
            <span>{t("run.novel.fps")}</span>
            <input
              type="number"
              min={1}
              max={60}
              step={1}
              value={form.fps}
              onChange={(e) => setForm({ fps: Number(e.target.value) || 10 })}
            />
          </label>
          <label className="row" style={{ gap: 8, alignItems: "center" }}>
            <input
              type="checkbox"
              checked={form.fixer}
              onChange={(e) => setForm({ fixer: e.target.checked })}
            />
            <span>{t("run.novel.fixer")}</span>
          </label>
          {form.fixer && (
            <div className="stack" style={{ gap: 8 }}>
              <p className="small muted">{t("run.novel.fixer_hint")}</p>
              <div className="grid-2" style={{ gap: 10 }}>
                <label className="field">
                  <span>{t("run.novel.fixer_mode")}</span>
                  <select
                    value={form.fixer_mode}
                    onChange={(e) =>
                      setForm({ fixer_mode: e.target.value as NovelSettings["fixer_mode"] })
                    }
                  >
                    <option value="full">{t("run.novel.fixer_mode.full")}</option>
                    <option value="holes">{t("run.novel.fixer_mode.holes")}</option>
                  </select>
                </label>
                <label className="field">
                  <span>{t("run.novel.fixer_dtype")}</span>
                  <select
                    value={form.fixer_dtype}
                    onChange={(e) =>
                      setForm({ fixer_dtype: e.target.value as NovelSettings["fixer_dtype"] })
                    }
                  >
                    <option value="auto">{t("run.novel.fixer_dtype.auto")}</option>
                    <option value="bf16">bf16</option>
                    <option value="fp16">fp16</option>
                    <option value="fp32">fp32</option>
                  </select>
                </label>
              </div>
            </div>
          )}
        </div>
      }
      confirmLabel={t("run.novel.start")}
      onClose={onClose}
      onConfirm={async () => {
        try {
          const payload = buildPayload();
          await post(`/api/runs/${seg(runId)}/renders`, payload);
          toast({ kind: "ok", title: t("run.novel.queued") });
          onSubmitted();
        } catch (err) {
          toast({ kind: "bad", title: t("run.novel.title"), detail: asApiError(err).message });
          throw err;
        }
      }}
    />
  );
}

export function NovelRenders({
  runId,
  sceneId,
  active,
  refreshKey,
  canRender,
  novelStage,
  compactEmpty = false,
  onOpenDialog,
}: {
  runId: string;
  sceneId: string;
  active: boolean;
  refreshKey: number;
  canRender: boolean;
  novelStage?: { status: string; error?: { message?: string } | null };
  compactEmpty?: boolean;
  onOpenDialog: () => void;
}) {
  const { t, locale } = useI18n();
  const toast = useToast();
  const renders = useApi<List<NovelRenderItem>>(`/api/runs/${seg(runId)}/renders`);
  const [playingId, setPlayingId] = useState<string | null>(null);
  const [showFixer, setShowFixer] = useState<Record<string, boolean>>({});
  const [confirmDelete, setConfirmDelete] = useState<NovelRenderItem | null>(null);

  useEffect(() => {
    if (refreshKey > 0) renders.reload();
  }, [refreshKey]);

  const items = renders.data?.items ?? [];
  const lastStopped = novelStage?.status === "failed" || novelStage?.status === "cancelled";
  if (!canRender && items.length === 0 && !lastStopped) return null;

  return (
    <section className="stack" style={{ gap: 12 }}>
      <div className="row wrap" style={{ gap: 10, alignItems: "center" }}>
        <h3 style={{ margin: 0 }}>{t("run.novel.list_title")}</h3>
        <span className="small muted">{items.length > 0 ? `(${items.length})` : ""}</span>
        {canRender && (
          <button
            className="btn sm"
            style={{ marginLeft: "auto" }}
            disabled={active}
            onClick={onOpenDialog}
          >
            <Film size={16} />
            {t("run.action.novel")}
          </button>
        )}
      </div>

      {lastStopped && (
        <Note
          kind={novelStage?.status === "failed" ? "error" : "warn"}
          role="alert"
          actions={
            canRender ? (
              <button className="btn sm" disabled={active} onClick={onOpenDialog}>
                <Film size={15} />
                {t("run.novel.retry")}
              </button>
            ) : undefined
          }
        >
          {novelStage?.status === "failed"
            ? t("run.novel.last_failed", {
                message: novelStage.error?.message || t("common.status.failed"),
              })
            : t("run.novel.last_cancelled")}
        </Note>
      )}

      {items.length === 0 ? (
        compactEmpty ? (
          <div className="compact-empty">
            <div>
              <strong style={{ fontSize: 13 }}>{t("run.novel.empty")}</strong>
              <div className="small muted">{t("run.novel.empty_hint")}</div>
            </div>
          </div>
        ) : (
          <Empty title={t("run.novel.empty")}>
            <p>{t("run.novel.empty_hint")}</p>
          </Empty>
        )
      ) : (
        <div className="stack" style={{ gap: 12 }}>
          {items.map((item) => {
            const isOpen = playingId === item.render_id;
            return (
              <div className="panel" key={item.render_id} style={{ padding: 12 }}>
                <div className="row wrap" style={{ gap: 10, alignItems: "center" }}>
                  <div className="grow">
                    <div>
                      <strong>{item.name || item.render_id}</strong>{" "}
                      {item.name && <span className="id small muted">{item.render_id}</span>}
                    </div>
                    <div className="small muted">
                      {summarizeParams(item, t)} · {ago(item.created_utc, locale)}
                    </div>
                  </div>
                  <button
                    className="btn sm"
                    onClick={() => setPlayingId(isOpen ? null : item.render_id)}
                  >
                    <Play size={15} />
                    {isOpen ? t("run.novel.hide_video") : t("run.novel.play")}
                  </button>
                  <a className="btn sm ghost" href={`${item.video_url}?download=1`} download>
                    <Download size={15} />
                    {t("artifacts.download")}
                  </a>
                  {item.fixer_video_url && (
                    <a className="btn sm ghost" href={`${item.fixer_video_url}?download=1`} download>
                      <Download size={15} />
                      {t("run.novel.download_fixer")}
                    </a>
                  )}
                  <button
                    className="btn sm ghost"
                    disabled={active}
                    title={t("common.action.delete")}
                    onClick={() => setConfirmDelete(item)}
                  >
                    <Trash2 size={15} />
                  </button>
                </div>

                {item.synthetic_timeline && (
                  <div style={{ marginTop: 8 }}>
                    <Note kind="warn">
                      {t("run.novel.synthetic_warning", {
                        cmd: `d2s scene timestamps ${sceneId} --source <thư mục gốc>`,
                      })}
                    </Note>
                  </div>
                )}

                {item.postprocess_error && (
                  <div style={{ marginTop: 8 }}>
                    <Note kind="warn" role="alert">
                      {t("run.novel.postprocess_failed", { message: item.postprocess_error })}
                    </Note>
                  </div>
                )}

                {isOpen && (
                  <div style={{ marginTop: 10 }}>
                    {item.fixer_video_url && (
                      <div className="row" style={{ gap: 8, marginBottom: 8 }}>
                        <button
                          className={showFixer[item.render_id] ? "btn sm ghost" : "btn sm"}
                          onClick={() => setShowFixer({ ...showFixer, [item.render_id]: false })}
                        >
                          {t("run.novel.video_render")}
                        </button>
                        <button
                          className={showFixer[item.render_id] ? "btn sm" : "btn sm ghost"}
                          onClick={() => setShowFixer({ ...showFixer, [item.render_id]: true })}
                        >
                          {t("run.novel.video_fixer")}
                        </button>
                      </div>
                    )}
                    <video
                      key={showFixer[item.render_id] ? "fixer" : "render"}
                      src={
                        showFixer[item.render_id] && item.fixer_video_url
                          ? item.fixer_video_url
                          : item.video_url
                      }
                      controls
                      preload="metadata"
                      style={{ width: "100%", maxHeight: 480, borderRadius: 6 }}
                    />
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {confirmDelete && (
        <Confirm
          title={t("run.novel.delete_title")}
          body={t("run.novel.delete_body", {
            name: confirmDelete.name || confirmDelete.render_id,
          })}
          confirmLabel={t("common.action.delete")}
          danger
          onClose={() => setConfirmDelete(null)}
          onConfirm={async () => {
            try {
              await del(`/api/runs/${seg(runId)}/renders/${seg(confirmDelete.render_id)}`);
              toast({ kind: "ok", title: t("run.novel.deleted") });
              if (playingId === confirmDelete.render_id) setPlayingId(null);
              renders.reload();
            } catch (err) {
              toast({
                kind: "bad",
                title: t("run.novel.delete_title"),
                detail: asApiError(err).message,
              });
              throw err;
            }
          }}
        />
      )}
    </section>
  );
}
