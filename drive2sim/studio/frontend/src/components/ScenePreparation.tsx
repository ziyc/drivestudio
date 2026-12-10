// Làm giàu cấp cảnh qua cùng cache mà các run sử dụng.
import { useState } from "react";
import { asApiError, post, seg, useApi } from "../api/client";
import { useI18n } from "../i18n";
import { useLive } from "../live";
import { ErrorBox, InfoTip, Loading, Note, Panel, useToast } from "./ui";

type Backend = { name: string; description: string; unavailable_reason: string | null; fixture_only: boolean };
type CachedArtifact = { cache_key: string; stage_id: string };
type Preparation = { status: Record<string, { ready: boolean; cached?: CachedArtifact[] }>; autolabel_backends: Backend[] };

export function ScenePreparation({ sceneId, missingInputs = false }: { sceneId: string; missingInputs?: boolean }) {
  const { t } = useI18n();
  const live = useLive();
  const toast = useToast();
  const data = useApi<Preparation>(`/api/scenes/${seg(sceneId)}/preparation?_=${live.tick}`);
  const [backend, setBackend] = useState("centerpoint");
  const [busy, setBusy] = useState(false);
  const [instancesKey, setInstancesKey] = useState("");
  const [depthKey, setDepthKey] = useState("");
  const selected = data.data?.autolabel_backends.find(item => item.name === backend);
  async function prepare(stage: string, chosen: string) {
    setBusy(true);
    try {
      const inputKeys = stage === "prep.road" ? {
        ...(instancesKey ? { instances: instancesKey } : {}),
        ...(depthKey ? { depth: depthKey } : {}),
      } : {};
      await post(`/api/scenes/${seg(sceneId)}/prepare`, { stage_id: stage, input_keys: inputKeys, params: { backend: chosen, ...(chosen === "gt_noise" ? { tracker: "greedy" } : {}) } });
      toast({ kind: "ok", title: t("scene.prepare.queued") });
      data.reload();
    } catch (error) {
      toast({ kind: "bad", title: t("scene.prepare.failed"), detail: asApiError(error).message });
    } finally { setBusy(false); }
  }
  return <details className="scene-preparation">
    <summary>
      <span className="scene-preparation-heading">{t("scene.prepare.title")}</span>
      <span className="small muted">{t("scene.prepare.summary")}</span>
    </summary>
    <Panel>
      <div className="scene-preparation-intro">
        <p>{t("scene.prepare.purpose")}</p>
        <p className="small muted">{t("scene.prepare.detail")}</p>
      </div>
      {missingInputs && <Note kind="warn" title={t("scene.prepare.missing_title")}>{t("scene.prepare.missing_help")}</Note>}
      {data.error && <ErrorBox error={data.error} />}
      {!data.data && !data.error && <Loading rows={2} />}
      <div className="scene-preparation-grid">
        <section className="scene-preparation-group">
          <div className="scene-preparation-group-head">
            <h3>{t("scene.prepare.labels_title")}</h3>
            <InfoTip label={t("scene.prepare.labels_info")}>{t("scene.prepare.labels_help")}</InfoTip>
          </div>
          <p className="small muted">{t("scene.prepare.labels_description")}</p>
          <label className="field">
            <span>{t("scene.prepare.backend")}<InfoTip label={t("scene.prepare.backend_info")}>{t("scene.prepare.backend_help")}</InfoTip></span>
            <select value={backend} onChange={event => setBackend(event.target.value)}>
              {(data.data?.autolabel_backends ?? []).map(item => <option value={item.name} key={item.name}>
                {item.name}{item.fixture_only ? ` (${t("scene.prepare.fixture")})` : ""}
              </option>)}
            </select>
          </label>
          {selected && <p className="small muted scene-backend-description">{selected.description}</p>}
          {selected?.fixture_only && <Note kind="warn">{t("scene.prepare.fixture_help")}</Note>}
          {selected?.unavailable_reason && <Note kind="warn" role="status">{selected.unavailable_reason}</Note>}
          <div className="scene-preparation-action">
            <button className="btn" disabled={busy || !selected || !!selected.unavailable_reason}
              onClick={() => void prepare("prep.autolabel", backend)}>{t("scene.prepare.autolabel")}</button>
          </div>
        </section>
        <section className="scene-preparation-group">
          <div className="scene-preparation-group-head">
            <h3>{t("scene.prepare.road_title")}</h3>
            <InfoTip label={t("scene.prepare.road_info")}>{t("scene.prepare.road_help")}</InfoTip>
          </div>
          <p className="small muted">{t("scene.prepare.road_description")}</p>
          <label className="field">
            <span>{t("scene.prepare.road_instances")}<InfoTip label={t("scene.prepare.instances_info")}>{t("scene.prepare.instances_help")}</InfoTip></span>
            <select value={instancesKey} onChange={event => setInstancesKey(event.target.value)}>
              <option value="">{t("scene.prepare.original_instances")}</option>
              {(data.data?.status.instances?.cached ?? []).map((item, index) => <option key={item.cache_key} value={item.cache_key} title={item.cache_key}>{t("scene.prepare.cached_option", { index: index + 1, key: item.cache_key.slice(-12) })}</option>)}
            </select>
          </label>
          <label className="field">
            <span>{t("scene.prepare.road_depth")}<InfoTip label={t("scene.prepare.geometry_info")}>{t("scene.prepare.geometry_help")}</InfoTip></span>
            <select value={depthKey} onChange={event => setDepthKey(event.target.value)}>
              <option value="">{t("scene.prepare.original_geometry")}</option>
              {(data.data?.status.points_init?.cached ?? []).map((item, index) => <option key={item.cache_key} value={item.cache_key} title={item.cache_key}>{t("scene.prepare.cached_option", { index: index + 1, key: item.cache_key.slice(-12) })}</option>)}
            </select>
          </label>
          <p className="small muted scene-road-limit">{t("scene.prepare.road_limit")}</p>
          <div className="scene-preparation-action">
            <button className="btn" disabled={busy} onClick={() => void prepare("prep.road", "lidar_traj")}>
              {t("scene.prepare.road")}
            </button>
          </div>
        </section>
      </div>
      {data.data && <div className="scene-preparation-status">
        <span className="small muted">{t("scene.prepare.available")}<InfoTip label={t("scene.prepare.available_info")}>{t("scene.prepare.available_help")}</InfoTip></span>
        {Object.entries(data.data.status).filter(([, value]) => value.ready)
          .map(([name]) => <span className="tag" key={name}>{t(`scene.prepare.data.${name}`)}</span>)}
        {!Object.values(data.data.status).some(value => value.ready) && <span className="small muted">{t("scene.prepare.empty")}</span>}
      </div>}
    </Panel>
  </details>;
}
