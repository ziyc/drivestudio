// Thêm cảnh từ dữ liệu gốc (như `d2s source inspect` rồi `d2s scene ingest`): nhập đường dẫn thư
// mục trên máy chạy Studio, xem tool nhận ra gì, chọn phiên bản và chuỗi, rồi ingest ở nền. Kết quả
// hiện trong ngăn "Hoạt động" và thông báo nổi khi xong. Dữ liệu nằm trên máy người dùng (Studio
// chạy trên máy khác) thì tải lên trước bằng UploadSource; nằm trên Google Drive thì lấy về bằng
// DriveSource. Xong thì xem thư mục đã tải.
import { FolderOpen, FolderSearch } from "lucide-react";
import { useMemo, useState } from "react";
import { api, asApiError, post, useApi, type ApiError } from "../api/client";
import type { Job, List, Manifest, SourceReport } from "../api/types";
import { useI18n } from "../i18n";
import { useLive } from "../live";
import { Drawer, ErrorBox, InfoTip, Note, useToast, yesNo } from "./ui";
import { DriveSource } from "./DriveSource";
import { UploadSource } from "./UploadSource";

const PATH_KEY = "d2s.ingest.path";

export function IngestDrawer({ onClose }: { onClose: () => void }) {
  const { t } = useI18n();
  const toast = useToast();
  const live = useLive();
  const scenes = useApi<List<Manifest>>(`/api/scenes?_=${live.tick}`);
  const [path, setPath] = useState(() => {
    try {
      return localStorage.getItem(PATH_KEY) ?? "";
    } catch {
      return "";
    }
  });
  const [report, setReport] = useState<SourceReport | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);
  const [version, setVersion] = useState("");
  const [sequence, setSequence] = useState("");
  const [filter, setFilter] = useState("");
  const [sceneId, setSceneId] = useState("");
  const [interpolate, setInterpolate] = useState(4);
  // Lựa chọn riêng của converter (như --calib, --cameras, --start-frame, --num-frames của CLI).
  const [calib, setCalib] = useState("");
  const [cameras, setCameras] = useState<string[]>([]); // rỗng: mặc định của converter
  const [startFrame, setStartFrame] = useState(0);
  const [numFrames, setNumFrames] = useState("");

  const [picking, setPicking] = useState(false);
  const [folders, setFolders] = useState<string[]>([]);
  const [inspected, setInspected] = useState("");
  const [inspectedCalib, setInspectedCalib] = useState("");

  const inspect = async (target: string = path, calibDir: string = calib) => {
    setBusy(true);
    setError(null);
    setFolders([]);
    setReport(null);
    try {
      localStorage.setItem(PATH_KEY, target);
    } catch {
      // không lưu được đường dẫn: bỏ qua
    }
    try {
      const result = await post<SourceReport>("/api/sources/inspect", { path: target, calib: calibDir.trim() || null });
      setReport(result);
      setInspected(target);
      setInspectedCalib(calibDir.trim());
      setCameras((chosen) => chosen.filter((c) => result.cameras.includes(c)));
      const versions = Object.keys(result.versions);
      setVersion(versions[0] ?? "");
      setSequence(versions.length ? result.versions[versions[0]][0] ?? "" : "");
    } catch (err) {
      setError(asApiError(err));
    } finally {
      setBusy(false);
    }
  };

  // Hộp thoại chọn thư mục của hệ điều hành, mở trên máy chạy Studio (trình duyệt không cho biết
  // đường dẫn thật). Chọn xong thì điền vào ô và xem thư mục luôn.
  const pick = async (forCalib = false) => {
    setPicking(true);
    setError(null);
    try {
      const result = await post<{ path: string | null }>("/api/pick-folder", { start: (forCalib ? calib : path) || null });
      if (result.path) {
        if (forCalib) {
          setCalib(result.path);
          await inspect(inspected || path, result.path);
        } else {
          setPath(result.path);
          await inspect(result.path);
        }
      }
    } catch (err) {
      const failure = asApiError(err);
      if (!forCalib && failure.status === 409) {
        try {
          const uploads = await api<{ items: { path_abs: string; partial: boolean }[] }>("/api/sources/uploads");
          const paths = uploads.items.filter((item) => !item.partial).map((item) => item.path_abs);
          setFolders(paths);
          if (!paths.length) setError(failure);
        } catch (fallbackError) { setError(asApiError(fallbackError)); }
      } else setError(failure);
    } finally {
      setPicking(false);
    }
  };

  const sequences = useMemo(() => {
    const all = report?.versions[version] ?? [];
    return filter ? all.filter((s) => s.toLowerCase().includes(filter.toLowerCase())) : all;
  }, [report, version, filter]);

  const ingest = async () => {
    setBusy(true);
    setError(null);
    try {
      // Nạp đúng thư mục đã xem (dataset, phiên bản, chuỗi lấy từ báo cáo của nó), không phải chữ
      // đang có trong ô: sửa ô sau khi xem mà không xem lại thì báo cáo không còn khớp.
      const job = await post<Job>("/api/sources/ingest", {
        path: inspected,
        source_type: report?.dataset,
        version: version || null,
        sequence,
        scene_id: effectiveId || null,
        interpolate_n: interpolate,
        calib: calib.trim() || null,
        cameras: cameras.length ? cameras : null,
        start_frame: startFrame,
        num_frames: numFrames ? Number(numFrames) : null,
      });
      toast({ kind: "ok", title: t("ingest.toast.queued"), detail: job.label });
      live.refreshJobs();
      onClose();
    } catch (err) {
      setError(asApiError(err));
    } finally {
      setBusy(false);
    }
  };

  const defaultId = report?.dataset && sequence ? `${report.dataset}_${sequence.toLowerCase().replace(/[^a-z0-9_-]/g, "-")}` : "";
  const customId = sceneId.trim().toLowerCase().replace(/[^a-z0-9_-]/g, "-");
  const prefix = report?.dataset ? `${report.dataset}_` : "";
  const effectiveId = customId ? (customId.startsWith(prefix) ? customId : `${prefix}${customId}`) : defaultId;
  const duplicate = Boolean(effectiveId && scenes.data?.items.some((s) => s.scene_id === effectiveId));
  const inProgress = live.jobs.some((job) => job.kind === "ingest" && job.target === `scene:${effectiveId}` && (job.status === "queued" || job.status === "running"));
  const nameWarning = duplicate ? t("ingest.scene_exists", { name: effectiveId }) : inProgress ? t("ingest.scene_busy", { name: effectiveId }) : null;
  const versions = Object.keys(report?.versions ?? {});
  const hasOptions = report?.dataset === "phenikaa" || report?.dataset === "kitti360";
  // Lỗi inspect làm ingest hỏng (thiếu calib, thiếu LiDAR...): khoá nút cho tới khi sửa và xem lại.
  // nuScenes thiếu sweeps/ vẫn nạp được khi tắt nội suy (interpolate = 0).
  const blocked = (Boolean(report?.errors?.length) && !(report?.dataset === "nuscenes" && interpolate === 0))
    || (report?.dataset === "phenikaa" && calib.trim() !== inspectedCalib);

  return (
    <Drawer
      title={t("ingest.title")}
      info={t("ingest.lede")}
      onClose={onClose}
      foot={
        <>
          <button className="btn" onClick={onClose}>
            {t("common.action.cancel")}
          </button>
          <button className="btn primary" onClick={ingest} disabled={!report?.ingest_supported || !sequence || busy || blocked || Boolean(nameWarning) || (interpolate > 0 && Boolean(report?.missing_sweeps?.length))}>
            {t("ingest.action.start")}
          </button>
        </>
      }
    >
      <form
        className="row"
        onSubmit={(e) => {
          e.preventDefault();
          void inspect();
        }}
      >
        <label className="field grow">
          <span>{t("ingest.field.path")}</span>
          <input type="text" value={path} onChange={(e) => setPath(e.target.value)} placeholder="/data/nuscenes" autoFocus spellCheck={false} />
        </label>
        <button
          className="btn icon"
          type="button"
          onClick={() => void pick(false)}
          disabled={busy || picking}
          title={picking ? t("ingest.action.picking") : t("ingest.action.pick")}
          aria-label={t("ingest.action.pick")}
          style={{ alignSelf: "flex-end" }}
        >
          <FolderOpen size={19} />
        </button>
        <button className="btn" type="submit" disabled={!path || busy} style={{ alignSelf: "flex-end" }}>
          <FolderSearch size={19} />
          {t("ingest.action.inspect")}
        </button>
      </form>
      {folders.length > 0 && <div className="row wrap">{folders.map((folder) => (
        <button type="button" className="btn sm" key={folder} onClick={() => { setPath(folder); void inspect(folder); }}>
          <FolderOpen size={15} />{folder}
        </button>
      ))}</div>}
      <UploadSource
        onUploaded={(uploaded) => {
          setPath(uploaded);
          void inspect(uploaded);
        }}
      />
      <DriveSource
        onPulled={(pulled) => {
          setPath(pulled);
          void inspect(pulled);
        }}
      />
      <ErrorBox error={error} />

      {report && (
        <>
          <dl className="facts">
            <div>
              <dt>{t("ingest.fact.dataset")}</dt>
              <dd>{report.dataset ?? t("ingest.fact.unknown")}</dd>
            </div>
            <div>
              <dt>{t("ingest.fact.cameras")}</dt>
              <dd>{report.cameras.length || "–"}</dd>
            </div>
            <div>
              <dt>LiDAR</dt>
              <dd>{yesNo(report.has_lidar, t)}</dd>
            </div>
            <div>
              <dt>{t("ingest.fact.cuboids")}</dt>
              <dd>{yesNo(report.has_cuboids, t)}</dd>
            </div>
          </dl>
          {report.candidates.map((candidate) => (
            <button type="button" className="btn" key={candidate.path} disabled={busy}
              onClick={() => { setPath(candidate.path); void inspect(candidate.path); }}>
              <FolderOpen size={16} />{candidate.path} · {candidate.dataset}
            </button>
          ))}
          {!report.candidates.length && report.notes.map((note) => (
            <Note key={note} kind={report.ingest_supported ? "info" : "warn"}>
              {note}
            </Note>
          ))}
          {(report.errors ?? []).map((message) => (
            <Note key={message} kind="warn">{message}</Note>
          ))}
          {!report.ingest_supported && report.inventory.length > 0 && (
            <div className="table-wrap panel">
              <table>
                <tbody>
                  {report.inventory.map((item, index) => (
                    <tr key={index}>
                      <td>{String(item.path ?? item.suffix ?? "")}</td>
                      <td className="num">{String(item.count ?? "")}</td>
                      <td className="muted">{Array.isArray(item.resolution) ? item.resolution.join("×") : ""}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {report.ingest_supported && (
            <div className="stack" style={{ gap: 15 }}>
              {versions.length > 1 && (
                <label className="field">
                  <span>{t("ingest.field.version")}</span>
                  <select
                    value={version}
                    onChange={(e) => {
                      setVersion(e.target.value);
                      setSequence(report.versions[e.target.value][0] ?? "");
                    }}
                  >
                    {versions.map((v) => (
                      <option key={v} value={v}>
                        {v || t("ingest.field.no_version")} ({report.versions[v].length})
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <label className="field">
                <span>{t("ingest.field.sequence", { count: report.versions[version]?.length ?? 0 })}</span>
                {(report.versions[version]?.length ?? 0) > 12 && (
                  <input type="search" value={filter} onChange={(e) => setFilter(e.target.value)} placeholder={t("ingest.field.filter")} />
                )}
                <select size={Math.min(8, Math.max(3, sequences.length))} value={sequence} onChange={(e) => setSequence(e.target.value)} style={{ height: "auto", padding: 6 }}>
                  {sequences.map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </label>
              <div className="form-grid">
                <label className="field">
                  <span>{t("ingest.field.scene_id")}</span>
                  <input type="text" value={sceneId} onChange={(e) => { setSceneId(e.target.value); setError(null); }} placeholder={defaultId} spellCheck={false} aria-label={t("ingest.field.scene_id")} aria-invalid={Boolean(nameWarning)} aria-describedby={nameWarning ? "ingest-scene-name-warning" : undefined} />
                  <span className="small muted">{t("ingest.scene_name_preview", { name: effectiveId })}</span>
                  {nameWarning && <span id="ingest-scene-name-warning" className="small" role="status" style={{ color: "var(--warn)" }}>{nameWarning}</span>}
                </label>
                {report.dataset === "kitti360" && (
                  <>
                    <label className="field">
                      <span>
                        {t("ingest.field.start_frame")}
                        <InfoTip>{t("ingest.field.start_frame_hint")}</InfoTip>
                      </span>
                      <input type="number" min={0} value={startFrame} onChange={(e) => setStartFrame(Math.max(0, Number(e.target.value)))} />
                    </label>
                    <label className="field">
                      <span>
                        {t("ingest.field.num_frames")}
                        <InfoTip>{t("ingest.field.num_frames_hint")}</InfoTip>
                      </span>
                      <input type="number" min={1} value={numFrames} placeholder={t("ingest.field.num_frames_all")} onChange={(e) => setNumFrames(e.target.value)} />
                    </label>
                  </>
                )}
                {report.dataset === "nuscenes" && (
                  <label className="field">
                    <span>
                      {t("ingest.field.interpolate")}
                      <InfoTip>{t("ingest.field.interpolate_hint")}</InfoTip>
                    </span>
                    <input type="number" min={0} value={interpolate} onChange={(e) => setInterpolate(Number(e.target.value))} />
                  </label>
                )}
              </div>
              {hasOptions && report.cameras.length > 0 && (
                <fieldset className="field">
                  <span>
                    {t("ingest.field.cameras")}
                    <InfoTip>{t(`ingest.field.cameras_hint.${report.dataset}`)}</InfoTip>
                  </span>
                  <div className="row wrap" style={{ gap: 10 }}>
                    {report.cameras.map((camera) => (
                      <label key={camera} className="row" style={{ gap: 5 }}>
                        <input
                          type="checkbox"
                          checked={cameras.includes(camera)}
                          onChange={(e) => setCameras((chosen) => (e.target.checked ? [...chosen, camera] : chosen.filter((c) => c !== camera)))}
                        />
                        <span className="mono small">{camera}</span>
                      </label>
                    ))}
                  </div>
                  <span className="small muted">{cameras.length ? t("ingest.field.cameras_chosen", { count: cameras.length }) : t("ingest.field.cameras_default")}</span>
                </fieldset>
              )}
            </div>
          )}
          {report.dataset === "phenikaa" && (
            <form
              className="row"
              style={{ marginTop: 12 }}
              onSubmit={(e) => {
                e.preventDefault();
                void inspect(inspected || path);
              }}
            >
              <label className="field grow">
                <span>
                  {t("ingest.field.calib")}
                  <InfoTip>{t("ingest.field.calib_hint")}</InfoTip>
                </span>
                <input type="text" value={calib} onChange={(e) => setCalib(e.target.value)} placeholder={t("ingest.field.calib_placeholder")} spellCheck={false} />
              </label>
              <button className="btn icon" type="button" onClick={() => void pick(true)} disabled={busy || picking} aria-label={t("ingest.action.pick")} title={t("ingest.action.pick")} style={{ alignSelf: "flex-end" }}>
                <FolderOpen size={19} />
              </button>
              <button className="btn" type="submit" disabled={busy} style={{ alignSelf: "flex-end" }}>
                <FolderSearch size={19} />
                {t("ingest.action.recheck")}
              </button>
            </form>
          )}
          {blocked && report.ingest_supported && <Note kind="warn">{t("ingest.blocked")}</Note>}
        </>
      )}
    </Drawer>
  );
}
