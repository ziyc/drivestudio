// Thêm cảnh từ dữ liệu gốc (như `d2s source inspect` rồi `d2s scene ingest`): nhập đường dẫn thư
// mục trên máy chạy Studio, xem tool nhận ra gì, chọn phiên bản và chuỗi, rồi ingest ở nền. Kết quả
// hiện trong ngăn "Hoạt động" và thông báo nổi khi xong. Dữ liệu nằm trên máy người dùng (Studio
// chạy trên máy khác) thì tải lên trước bằng UploadSource; nằm trên Google Drive thì lấy về bằng
// DriveSource. Xong thì xem thư mục đã tải.
import { ArrowUp, Check, FileText, Folder, FolderOpen, FolderSearch, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api, asApiError, post, useApi, type ApiError } from "../api/client";
import type { Job, List, Manifest, ProbeChecklistItem, SourceReport } from "../api/types";
import { useI18n } from "../i18n";
import { useLive } from "../live";
import { Drawer, ErrorBox, InfoTip, Note, Segmented, useToast, yesNo } from "./ui";
import { DriveSource } from "./DriveSource";
import { UploadSource } from "./UploadSource";

const PATH_KEY = "d2s.ingest.path";

export function IngestDrawer({ onClose }: { onClose: () => void }) {
  const { t } = useI18n();
  const toast = useToast();
  const live = useLive();
  const scenes = useApi<List<Manifest>>(`/api/scenes?_=${live.tick}`);
  const [source, setSource] = useState<"server" | "upload" | "drive">("server");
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
  const [customChoices, setCustomChoices] = useState<Record<string, string>>({});
  const [roleOverrides, setRoleOverrides] = useState<Record<string, string>>({});
  const [slamJob, setSlamJob] = useState<string | null>(null);
  const [cameraHeight, setCameraHeight] = useState(1.65);
  const [pickingRole, setPickingRole] = useState<ProbeChecklistItem | null>(null);

  const [picking, setPicking] = useState(false);
  const [browseFor, setBrowseFor] = useState<"path" | "calib" | null>(null);
  const [headlessPicker, setHeadlessPicker] = useState(false);
  const [inspected, setInspected] = useState("");
  const [inspectedCalib, setInspectedCalib] = useState("");

  const inspect = async (
    target: string = path,
    calibDir: string = calib,
    overridesArg?: Record<string, string>,
  ) => {
    setBusy(true);
    setError(null);
    const sameTarget = target.trim() === inspected.trim();
    const nextOverrides = overridesArg !== undefined ? overridesArg : sameTarget ? roleOverrides : {};
    if (!sameTarget && overridesArg === undefined) {
      setRoleOverrides({});
      setPickingRole(null);
    }
    try {
      localStorage.setItem(PATH_KEY, target);
    } catch {
      // không lưu được đường dẫn: bỏ qua
    }
    try {
      const payload: Record<string, unknown> = {
        path: target,
        calib: calibDir.trim() || null,
      };
      if (Object.keys(nextOverrides).length > 0) {
        payload.role_overrides = nextOverrides;
      }
      const result = await post<SourceReport>("/api/sources/inspect", payload);
      setReport(result);
      setInspected(target);
      setInspectedCalib(calibDir.trim());
      setCameras((chosen) => chosen.filter((c) => result.cameras.includes(c)));
      const defaults: Record<string, string> = {};
      for (const amb of result.probe?.ambiguities ?? []) {
        defaults[amb.field] = amb.suggested;
      }
      setCustomChoices(defaults);
      const versions = Object.keys(result.versions);
      setVersion(versions[0] ?? "");
      setSequence(versions.length ? result.versions[versions[0]][0] ?? "" : "");
    } catch (err) {
      setError(asApiError(err));
    } finally {
      setBusy(false);
    }
  };

  const applyRoleOverride = async (role: string, chosenPath: string) => {
    const next = { ...roleOverrides, [role]: chosenPath };
    setRoleOverrides(next);
    setPickingRole(null);
    await inspect(inspected || path, calib, next);
  };

  const estimatePoses = async () => {
    setBusy(true);
    setError(null);
    try {
      const job = await post<Job>("/api/sources/slam", {
        path: inspected || path, role_overrides: roleOverrides, camera_height: cameraHeight,
      });
      setSlamJob(job.job_id);
    } catch (err) {
      setError(asApiError(err));
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    if (!slamJob) return;
    let active = true;
    const timer = window.setInterval(async () => {
      try {
        const job = await api<Job>(`/api/jobs/${slamJob}`);
        if (!active) return;
        if (job.status === "succeeded" && job.result) {
          setSlamJob(null);
          await applyRoleOverride("ego_pose", job.result);
        } else if (job.status === "failed") {
          setSlamJob(null);
          setError(asApiError(new Error(job.error || "COLMAP failed")));
        }
      } catch (err) {
        if (active) setError(asApiError(err));
      }
    }, 1500);
    return () => { active = false; window.clearInterval(timer); };
  }, [slamJob]);

  const clearRoleOverride = async (role: string) => {
    const next = { ...roleOverrides };
    delete next[role];
    setRoleOverrides(next);
    await inspect(inspected || path, calib, next);
  };

  // Hộp thoại chọn thư mục của hệ điều hành, mở trên máy chạy Studio (trình duyệt không cho biết
  // đường dẫn thật). Trên server không có giao diện đồ hoạ (/api/pick-folder trả 409), tự động mở
  // trình duyệt thư mục ngay trong trang web để chọn mà không phải gõ tay.
  const applyPicked = async (chosen: string, forCalib: boolean) => {
    setBrowseFor(null);
    if (forCalib) {
      setCalib(chosen);
      await inspect(inspected || path, chosen);
    } else {
      setPath(chosen);
      await inspect(chosen);
    }
  };

  const pick = async (forCalib = false) => {
    const target: "path" | "calib" = forCalib ? "calib" : "path";
    if (headlessPicker) {
      setBrowseFor((cur) => (cur === target ? null : target));
      return;
    }
    setPicking(true);
    setError(null);
    try {
      const result = await post<{ path: string | null }>("/api/pick-folder", { start: (forCalib ? calib : path) || null });
      if (result.path) await applyPicked(result.path, forCalib);
    } catch (err) {
      const apiErr = asApiError(err);
      if (apiErr.status === 409) {
        setHeadlessPicker(true);
        setBrowseFor(target);
      } else {
        setError(apiErr);
      }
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
        extrinsics_direction: customChoices.extrinsics_direction || null,
        coordinate_convention: customChoices.coordinate_convention || null,
        camera_model: customChoices.camera_model || null,
        role_overrides: Object.keys(roleOverrides).length ? roleOverrides : null,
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

  const slugSeq = sequence.toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/-{2,}/g, "-").replace(/^-+|-+$/g, "");
  const cleanSeq = report?.dataset && (slugSeq.startsWith(`${report.dataset}_`) || slugSeq.startsWith(`${report.dataset}-`)) && slugSeq.length > report.dataset.length + 1
    ? slugSeq.slice(report.dataset.length + 1)
    : slugSeq;
  const defaultId = report?.dataset && sequence ? `${report.dataset}_${cleanSeq || "scene"}` : "";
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
  const pathChanged = Boolean(report && source === "server" && path.trim() !== inspected.trim());
  const missingSweeps = interpolate > 0 && Boolean(report?.missing_sweeps?.length);
  const blocked = (Boolean(report?.errors?.length) && !(report?.dataset === "nuscenes" && interpolate === 0))
    || (report?.dataset === "phenikaa" && calib.trim() !== inspectedCalib);
  const ingestDisabled = !report?.ingest_supported || !sequence || busy || blocked || pathChanged || Boolean(nameWarning) || missingSweeps;
  const ingestDisabledReason = !report
    ? t("ingest.disabled.no_report")
    : pathChanged
      ? t("ingest.path_changed")
      : !report.ingest_supported
        ? t("ingest.disabled.unsupported")
        : !sequence
          ? t("ingest.disabled.no_sequence")
          : nameWarning
            ? nameWarning
            : missingSweeps
              ? t("ingest.disabled.sweeps")
              : blocked
                ? t("ingest.disabled.blocked")
                : undefined;

  return (
    <Drawer
      title={t("ingest.title")}
      info={t("ingest.lede")}
      onClose={onClose}
      foot={
        <>
          <button className="btn" onClick={onClose}>
            {report ? t("ingest.action.reject") : t("common.action.cancel")}
          </button>
          <button className="btn primary" onClick={ingest} disabled={ingestDisabled} title={ingestDisabledReason}>
            {report ? t("ingest.action.confirm") : t("ingest.action.start")}
          </button>
        </>
      }
    >
      <div className="source-options"><Segmented label={t("ingest.field.path")} value={source} onChange={setSource} options={[
        { value: "server", label: t("workspace.source.server") },
        { value: "upload", label: t("workspace.source.upload") },
        { value: "drive", label: t("workspace.source.drive") },
      ]} /></div>
      {source === "server" && <p className="small muted">{t("workspace.source.hint")}</p>}
      {source === "server" && <form
        className="row"
        onSubmit={(e) => {
          e.preventDefault();
          void inspect();
        }}
      >
        <label className="field grow">
          <span>{t("ingest.field.path")}</span>
          <input type="text" value={path} onChange={(e) => setPath(e.target.value)} placeholder="/data/nuscenes" data-initial-focus autoFocus spellCheck={false} />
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
      </form>}
      {source === "server" && browseFor === "path" && (
        <ServerFolderBrowser
          initialPath={path}
          onChoose={(chosen) => void applyPicked(chosen, false)}
          onClose={() => setBrowseFor(null)}
        />
      )}
      {source === "upload" && <UploadSource
        onUploaded={(uploaded) => {
          setPath(uploaded);
          void inspect(uploaded);
        }}
      />}
      {source === "drive" && <DriveSource
        onPulled={(pulled) => {
          setPath(pulled);
          void inspect(pulled);
        }}
      />}
      <Note kind="info">{t("ingest.custom_note")}</Note>
      {pathChanged && <Note kind="warn">{t("ingest.path_changed")}</Note>}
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
          {report.probe && (
            <div className="stack" style={{ gap: 10 }}>
              {report.probe.tree.length > 0 && (
                <details>
                  <summary className="small">{t("ingest.probe.tree")}</summary>
                  <pre className="small" style={{ maxHeight: 180, overflow: "auto", margin: "6px 0 0" }}>
                    {report.probe.tree.join("\n")}
                  </pre>
                </details>
              )}
              {report.probe.checklist && report.probe.checklist.length > 0 && (
                <div className="stack" style={{ gap: 6 }}>
                  <div className="row" style={{ justifyContent: "space-between", alignItems: "center" }}>
                    <strong className="small">{t("ingest.probe.checklist_title")}</strong>
                    <span className="small muted">
                      {t("ingest.probe.checklist_summary", {
                        ok: report.probe.checklist.filter((c) => c.status === "ok").length,
                        total: report.probe.checklist.length,
                      })}
                    </span>
                  </div>
                  <div className="table-wrap panel">
                    <table>
                      <thead>
                        <tr>
                          <th style={{ width: 28 }} />
                          <th>{t("ingest.probe.col_item")}</th>
                          <th>{t("ingest.probe.col_state")}</th>
                          <th>{t("ingest.probe.col_info")}</th>
                          <th className="nowrap">{t("ingest.probe.col_action")}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {report.probe.checklist.map((item) => {
                          const roleLabel = t(`ingest.probe.role_label.${item.role}`);
                          const statusCls =
                            item.status === "ok"
                              ? "check-info"
                              : item.status === "invalid"
                                ? "check-error"
                                : "muted";
                          const statusText =
                            item.status === "ok"
                              ? t("ingest.probe.valid")
                              : item.status === "invalid"
                                ? t("ingest.probe.invalid")
                                : t("ingest.probe.missing");
                          return (
                            <tr key={item.role}>
                              <td style={{ textAlign: "center" }}>
                                <input
                                  type="checkbox"
                                  checked={item.status === "ok"}
                                  readOnly
                                  aria-label={roleLabel}
                                  style={{ pointerEvents: "none" }}
                                />
                              </td>
                              <td>
                                <div className="stack" style={{ gap: 2 }}>
                                  <span className="small">
                                    <strong>{roleLabel}</strong>
                                  </span>
                                  {item.required && (
                                    <span className="small muted">{t("ingest.probe.required")}</span>
                                  )}
                                </div>
                              </td>
                              <td className="nowrap">
                                <span className={`status ${statusCls}`}>{statusText}</span>
                              </td>
                              <td className="small">
                                <div className="stack" style={{ gap: 2 }}>
                                  {item.path && (
                                    <span>
                                      <code className="small">{item.path}</code>
                                      {item.overridden && (
                                        <span className="muted"> · {t("ingest.probe.overridden")}</span>
                                      )}
                                    </span>
                                  )}
                                  {item.detail && (
                                    <span className={item.status === "invalid" ? "" : "muted"} style={item.status === "invalid" ? { color: "var(--err, #d33)" } : undefined}>
                                      {item.detail}
                                    </span>
                                  )}
                                  {item.auto_hint && item.status !== "ok" && (
                                    <span className="muted">
                                      <strong>{t("ingest.probe.auto_prefix")}</strong>{" "}
                                      {item.auto_hint_key ? t(item.auto_hint_key) : item.auto_hint}
                                    </span>
                                  )}
                                </div>
                              </td>
                              <td className="nowrap">
                                {item.role === "ego_pose" && item.status !== "ok" && (
                                  <div className="stack" style={{ gap: 4 }}>
                                    <label className="small">{t("ingest.slam.height")}
                                      <input type="number" min={0.2} max={6} step={0.01}
                                        value={cameraHeight} disabled={busy || Boolean(slamJob)}
                                        onChange={(event) => setCameraHeight(Number(event.target.value))} />
                                    </label>
                                    <span className="small muted">{t("ingest.slam.note")}</span>
                                    <button type="button" className="btn ghost sm"
                                      disabled={busy || Boolean(slamJob)} onClick={() => void estimatePoses()}>
                                      {t(slamJob ? "ingest.slam.running" : "ingest.slam.start")}
                                    </button>
                                  </div>
                                )}
                                {item.can_override && (
                                  <div className="row" style={{ gap: 4 }}>
                                    <button
                                      type="button"
                                      className="btn ghost sm"
                                      disabled={busy}
                                      onClick={() =>
                                        setPickingRole((cur) => (cur?.role === item.role ? null : item))
                                      }
                                    >
                                      <FolderOpen size={14} />
                                      {item.overridden ? t("ingest.probe.repick") : t("ingest.probe.pick_file")}
                                    </button>
                                    {item.overridden && (
                                      <button
                                        type="button"
                                        className="btn ghost icon sm"
                                        disabled={busy}
                                        title={t("ingest.probe.clear_override")}
                                        aria-label={t("ingest.probe.clear_override")}
                                        onClick={() => void clearRoleOverride(item.role)}
                                      >
                                        <X size={14} />
                                      </button>
                                    )}
                                  </div>
                                )}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                  {pickingRole && (
                    <ServerFolderBrowser
                      title={t("ingest.probe.picking_for", {
                        role: t(`ingest.probe.role_label.${pickingRole.role}`),
                      })}
                      initialPath={roleOverrides[pickingRole.role] || inspected || path}
                      includeFiles={pickingRole.override_kind !== "dir"}
                      allowFolder={pickingRole.override_kind !== "file"}
                      onChoose={(chosen) => void applyRoleOverride(pickingRole.role, chosen)}
                      onClose={() => setPickingRole(null)}
                    />
                  )}
                </div>
              )}
              {report.probe.groups.length > 0 && (
                <details>
                  <summary className="small muted">{t("ingest.probe.groups")} ({report.probe.groups.length})</summary>
                  <div className="table-wrap panel" style={{ marginTop: 6 }}>
                    <table>
                      <thead>
                        <tr>
                          <th>{t("ingest.probe.role")}</th>
                          <th>{t("ingest.probe.path")}</th>
                          <th className="num">{t("ingest.probe.count")}</th>
                          <th>{t("ingest.probe.status")}</th>
                          <th>{t("ingest.probe.detail")}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {report.probe.groups.map((g, idx) => (
                          <tr key={idx}>
                            <td className="mono small">{g.role}</td>
                            <td className="small">{g.path}</td>
                            <td className="num">{g.count}</td>
                            <td>
                              <span className={`status ${g.valid ? "check-info" : "check-error"}`}>
                                {g.valid ? t("ingest.probe.valid") : t("ingest.probe.invalid")}
                              </span>
                            </td>
                            <td className="small muted">{g.detail}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              )}
              {report.probe.ambiguities.length > 0 && (
                <div className="panel stack" style={{ gap: 10, padding: "10px 12px" }}>
                  <strong className="small">{t("ingest.probe.confirm_title")}</strong>
                  {report.probe.ambiguities.map((amb) => (
                    <label key={amb.field} className="field">
                      <span className="small">{amb.message}</span>
                      <select
                        value={customChoices[amb.field] ?? amb.suggested}
                        onChange={(e) =>
                          setCustomChoices((prev) => ({ ...prev, [amb.field]: e.target.value }))
                        }
                      >
                        {amb.choices.map((choice) => (
                          <option key={choice} value={choice}>
                            {choice}
                          </option>
                        ))}
                      </select>
                    </label>
                  ))}
                </div>
              )}
              {report.probe.method_readiness.length > 0 && (
                <div className="stack" style={{ gap: 4 }}>
                  <span className="small muted">{t("ingest.probe.readiness")}</span>
                  <div className="table-wrap panel">
                    <table>
                      <thead>
                        <tr>
                          <th>{t("scene.readiness.method")}</th>
                          <th>{t("scene.readiness.status")}</th>
                          <th>{t("scene.readiness.detail")}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {report.probe.method_readiness.map((item) => {
                          const opts = Object.entries(item.recommended_options ?? {})
                            .map(([k, v]) => `${k}=${String(v)}`)
                            .join(", ");
                          const detail =
                            item.status === "ready" || item.status === "ready_with_warnings"
                              ? [opts, item.camera_subset ? `camera: ${item.camera_subset.join(", ")}` : ""]
                                  .filter(Boolean)
                                  .join("; ")
                              : item.reasons[0] ?? "";
                          const cls =
                            item.status === "ready"
                              ? "check-info"
                              : item.status === "ready_with_warnings"
                                ? "check-warning"
                                : "check-error";
                          return (
                            <tr key={item.approach_id}>
                              <td className="mono small">{item.name}</td>
                              <td className="nowrap">
                                <span className={`status ${cls}`}>
                                  {t(`scene.readiness.status.${item.status}`)}
                                </span>
                              </td>
                              <td className="small muted">{detail}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
          {!report.probe && !report.ingest_supported && report.inventory.length > 0 && (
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
          {report.dataset === "phenikaa" && browseFor === "calib" && (
            <ServerFolderBrowser
              initialPath={calib || inspected || path}
              onChoose={(chosen) => void applyPicked(chosen, true)}
              onClose={() => setBrowseFor(null)}
            />
          )}
          {blocked && report.ingest_supported && <Note kind="warn">{t("ingest.blocked")}</Note>}
        </>
      )}
    </Drawer>
  );
}

interface BrowseResult {
  path: string;
  parent: string | null;
  dirs: { name: string; path: string }[];
  files?: { name: string; path: string }[];
  truncated: boolean;
  shortcuts: { label: string; path: string }[];
}

/** Trình duyệt thư mục (và file khi chọn bổ sung) trên máy chủ Studio. */
function ServerFolderBrowser({
  initialPath,
  onChoose,
  onClose,
  title,
  includeFiles = false,
  allowFolder = true,
}: {
  initialPath: string;
  onChoose: (path: string) => void;
  onClose: () => void;
  title?: string;
  includeFiles?: boolean;
  allowFolder?: boolean;
}) {
  const { t } = useI18n();
  const [current, setCurrent] = useState(initialPath.trim());
  const [data, setData] = useState<BrowseResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);
  const [query, setQuery] = useState("");

  const loadDir = async (target: string, fallback = false) => {
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams();
      if (target) params.set("path", target);
      if (includeFiles) params.set("include_files", "true");
      const qs = params.toString() ? `?${params.toString()}` : "";
      const res = await api<BrowseResult>(`/api/sources/browse${qs}`);
      setData(res);
      setCurrent(res.path);
      setQuery("");
    } catch (err) {
      if (fallback && target) {
        // Đường dẫn cũ trong ô không tồn tại: tự lùi về workdir của server để người dùng chọn lại.
        await loadDir("", false);
        return;
      }
      setError(asApiError(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadDir(initialPath.trim(), true);
  }, [includeFiles]);

  const dirs = useMemo(() => {
    const items = data?.dirs ?? [];
    const q = query.trim().toLowerCase();
    return q ? items.filter((d) => d.name.toLowerCase().includes(q)) : items;
  }, [data, query]);

  const files = useMemo(() => {
    const items = data?.files ?? [];
    const q = query.trim().toLowerCase();
    return q ? items.filter((f) => f.name.toLowerCase().includes(q)) : items;
  }, [data, query]);

  return (
    <div className="folder-browser stack" style={{ gap: 10 }}>
      <div className="row" style={{ justifyContent: "space-between", gap: 8 }}>
        <span className="small">
          <strong>{title ?? (includeFiles ? t("ingest.browse.title_files") : t("ingest.browse.title"))}</strong>
        </span>
        <button type="button" className="btn ghost icon sm" onClick={onClose} aria-label={t("common.action.close")} title={t("common.action.close")}>
          <X size={15} />
        </button>
      </div>
      {data && data.shortcuts.length > 0 && (
        <div className="row wrap" style={{ gap: 6 }}>
          {data.shortcuts.map((s) => (
            <button
              key={s.path}
              type="button"
              className={`btn ghost sm${data.path === s.path ? " active" : ""}`}
              onClick={() => void loadDir(s.path)}
              disabled={loading}
            >
              {s.label}
            </button>
          ))}
        </div>
      )}
      <div className="row" style={{ gap: 6 }}>
        <button
          type="button"
          className="btn ghost sm"
          onClick={() => data?.parent && void loadDir(data.parent)}
          disabled={loading || !data?.parent}
          title={t("ingest.browse.up")}
        >
          <ArrowUp size={15} />
          {t("ingest.browse.up")}
        </button>
        <code className="folder-browser-path grow" title={current}>{current || "…"}</code>
      </div>
      <input
        type="text"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder={t("ingest.browse.filter")}
        spellCheck={false}
      />
      <ErrorBox error={error} />
      <div className="folder-browser-list">
        {loading && !data && <p className="small muted" style={{ padding: 10 }}>{t("workspace.checking")}</p>}
        {!loading && data && dirs.length === 0 && files.length === 0 && (
          <p className="small muted" style={{ padding: 10 }}>{t("ingest.browse.empty")}</p>
        )}
        {dirs.map((dir) => (
          <button
            key={dir.path}
            type="button"
            className="folder-browser-item"
            onClick={() => void loadDir(dir.path)}
            disabled={loading}
          >
            <Folder size={15} />
            <span className="ellipsis">{dir.name}</span>
          </button>
        ))}
        {includeFiles &&
          files.map((file) => (
            <button
              key={file.path}
              type="button"
              className="folder-browser-item"
              onClick={() => onChoose(file.path)}
              disabled={loading}
              title={t("ingest.browse.select_file")}
            >
              <FileText size={15} />
              <span className="ellipsis">{file.name}</span>
            </button>
          ))}
      </div>
      {data?.truncated && <p className="small muted">{t("ingest.browse.truncated")}</p>}
      <div className="row" style={{ justifyContent: "flex-end", gap: 8 }}>
        <button type="button" className="btn ghost sm" onClick={onClose}>
          {t("common.action.cancel")}
        </button>
        {allowFolder && (
          <button type="button" className="btn primary sm" onClick={() => current && onChoose(current)} disabled={!current || loading}>
            <Check size={15} />
            {t("ingest.browse.select")}
          </button>
        )}
      </div>
    </div>
  );
}
