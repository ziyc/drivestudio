// Làm giàu cấp cảnh qua cùng cache mà các run sử dụng.
import { useState } from "react";
import { asApiError, post, seg, useApi } from "../api/client";
import { useI18n } from "../i18n";
import { useLive } from "../live";
import { ErrorBox, useToast } from "./ui";

type Backend = { name: string; description: string; unavailable_reason: string | null; fixture_only: boolean };
type CachedArtifact = { cache_key: string; stage_id: string };
type Preparation = { status: Record<string, { ready: boolean; cached?: CachedArtifact[] }>; autolabel_backends: Backend[] };

export function ScenePreparation({ sceneId }: { sceneId: string }) {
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
  return <section className="panel">
    <h2>{t("scene.prepare.title")}</h2>
    <p>{t("scene.prepare.detail")}</p>
    {data.error && <ErrorBox error={data.error} />}
    <label>{t("scene.prepare.backend")} <select value={backend} onChange={event => setBackend(event.target.value)}>
      {(data.data?.autolabel_backends ?? []).map(item => <option value={item.name} key={item.name}>
        {item.name}{item.fixture_only ? ` (${t("scene.prepare.fixture")})` : ""}
      </option>)}
    </select></label>
    {selected && <p>{selected.description}</p>}
    {selected?.unavailable_reason && <p role="status">{selected.unavailable_reason}</p>}
    <button className="btn" disabled={busy || !selected || !!selected.unavailable_reason}
      onClick={() => void prepare("prep.autolabel", backend)}>{t("scene.prepare.autolabel")}</button>
    <label>{t("scene.prepare.road_instances")} <select value={instancesKey} onChange={event => setInstancesKey(event.target.value)}>
      <option value="">{t("scene.prepare.original_instances")}</option>
      {(data.data?.status.instances?.cached ?? []).map(item => <option key={item.cache_key} value={item.cache_key}>{item.cache_key}</option>)}
    </select></label>
    <label>{t("scene.prepare.road_depth")} <select value={depthKey} onChange={event => setDepthKey(event.target.value)}>
      <option value="">{t("scene.prepare.original_geometry")}</option>
      {(data.data?.status.points_init?.cached ?? []).map(item => <option key={item.cache_key} value={item.cache_key}>{item.cache_key}</option>)}
    </select></label>
    <button className="btn" disabled={busy} onClick={() => void prepare("prep.road", "lidar_traj")}>
      {t("scene.prepare.road")}
    </button>
    {data.data && <p>{Object.entries(data.data.status).filter(([, value]) => value.ready)
      .map(([name]) => name).join(", ") || t("scene.prepare.empty")}</p>}
  </section>;
}
