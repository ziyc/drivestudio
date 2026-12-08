// Xem 3D: bốn mode cho một run, cộng kéo thả file.
// - Gói xem trước: Spark vẽ trong trình duyệt nền tĩnh và từng xe, phát lại xe theo khung.
// - Cảnh tĩnh: Spark vẽ scene.ply của run.
// - Video: phát các video MP4 mà stage train đã render theo camera gốc (đầy đủ mọi phần của model).
// - Render GPU: kiểm tra máy (GET /api/runs/{id}/render-check), rồi Studio bật viewer GPU của
//   DriveStudio (viser, POST /api/runs/{id}/gpu-viewer) và trang nhúng nó; viewer vẽ từ checkpoint
//   bằng renderer gốc nên đủ mọi phần của model.
// File kéo thả (.ply, .spz, .splat, .ksplat, .sog) chỉ đọc trong trình duyệt, không gửi lên server.
// Gói xem trước có tab Actor (L3): liệt kê, chọn, ẩn, xoá actor; pose xe và người vẽ theo phiên bản
// chỉnh sửa (viewer/actorEdit.ts) trước khi đưa vào SplatViewer.
import { ArrowLeft, Box, CarFront, CheckCircle2, Crosshair, FileUp, Info, LoaderCircle, Maximize2, Minimize2, Pause, Play, Power, Search, SlidersHorizontal, StepBack, StepForward, X, XCircle, Video as VideoIcon } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { api, asApiError, del, post, playableUrl, preferredVideo, seg, useApi, type ApiError } from "../api/client";
import type { ActorEdit, ActorList, ActorPoses, List, NovelRenderItem, Splats, Video } from "../api/types";
import { ActorPanel, type ActorState, type EditMode, type GizmoMode } from "../components/ActorPanel";
import { EditVersionBar } from "../components/EditVersionBar";
import { applyActorEdit, emptyEdit, hasActorChanges, withKey, withoutActor, withoutKey, withState, type PoseTable } from "../viewer/actorEdit";
import { useApproaches } from "../components/ConfigText";
import { ErrorBox, InfoTip, Note, PageHead, Panel, Segmented } from "../components/ui";
import { RoadScene } from "../components/Illustration";
import { RunInfo } from "../components/RunInfo";
import { useI18n } from "../i18n";
import { useLive } from "../live";
import { go, href } from "../router";
import type { RunItem } from "../runStatus";
import type { Trajectory } from "../api/generated/trajectory";
import { readRenderedTrajectory, trajectorySceneFrame, type RenderedTrajectory } from "../viewer/renderedTrajectory";
import { useExactFrame } from "../viewer/useExactFrame";
import { DEFAULT_FOV, novelTrajectory, SplatViewer, upAxisFromCameras, type HumanMotion, type SceneCamera, type SplatSource, type UpAxis } from "../viewer/engine";

/** Khoảng của thanh trượt (góc nhìn dọc, độ): như nhau với mọi camera, vì thanh trượt luôn điều khiển
 * một camera pinhole ảo; muốn đúng camera gốc thì dùng ô "Dùng tiêu cự của camera gốc". */
const FOV_MIN = 10;
const FOV_MAX = 170;

/** Trục lên ghi trong phần đầu file PLY do tool xuất ("comment drive2sim up=+z ..."), nếu có. */
async function headerUpAxis(picked: File): Promise<UpAxis | null> {
  const head = await picked.slice(0, 65536).text();
  const match = /comment drive2sim up=([+-])([xyz])/.exec(head);
  if (!match) return null;
  return (match[1] === "-" ? `-${match[2]}` : match[2]) as UpAxis;
}

/** Camera mở mặc định: camera trước (tên có "front" hoặc "0"), không thì camera đầu tiên. */
function defaultCamera(cameras: SceneCamera[]): number {
  const index = cameras.findIndex((camera) => /front|^0$|_0$/i.test(camera.name));
  return index >= 0 ? index : 0;
}

type CameraPath = "free" | "camera" | "novel" | "rendered";

const ACCEPT = ".ply,.spz,.splat,.ksplat,.sog,.zip";
type Source = "preview" | "ply" | "chunks" | "video" | "gpu" | "file";
const SPLAT_SOURCES: Source[] = ["preview", "ply", "chunks", "file"];
// Tốc độ phát, khung dữ liệu mỗi giây: nuScenes trong DriveStudio khoảng 10 khung mỗi giây.
const PLAYBACK_FPS = 10;
/** Phiên bản gói xem trước mà code xuất hiện tại ghi (``export_preview.SCHEMA_VERSION``). */
const PREVIEW_SCHEMA = "d2s-preview/0.3";
/** Chờ xuất lại gói tối đa bao lâu, hỏi lại mỗi bao lâu (ms). */
const REEXPORT_TIMEOUT_MS = 10 * 60 * 1000;
const REEXPORT_POLL_MS = 3000;
// Thanh bên: các tab xếp dọc thành icon; tab đang mở (hoặc thu gọn) nhớ theo trình duyệt (chỉ là
// tiện lợi; lỗi bộ nhớ thì bỏ qua). Giá trị cũ "open" là tab điều khiển.
const PANEL_KEY = "d2s.viewer.panel";
type PanelTab = "controls" | "actors" | "info";
type PanelState = PanelTab | "closed";

function readPanel(): PanelState {
  try {
    const value = window.localStorage.getItem(PANEL_KEY);
    return value === "closed" || value === "info" || value === "actors" ? value : "controls";
  } catch {
    return "controls";
  }
}

function formatBytes(bytes: number): string {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(2)} GB` : `${(bytes / 1e6).toFixed(1)} MB`;
}

interface GpuViewerStatus {
  state: "stopped" | "starting" | "running" | "exited";
  run_id: string | null;
  host?: string | null;
  port?: number | null;
  kind?: "viewer" | "frames" | null;
  url: string | null;
  exit_code: number | null;
  log: string;
}

/** Đường nhúng viewer GPU: luôn qua Studio (``/api/gpu-viewer/proxy/``), vì viewer chỉ nghe
 *  127.0.0.1 trên máy chạy Studio; mở Studio từ máy khác (Tailscale, SSH) thì trình duyệt không tới
 *  được cổng riêng của viewer. ``port`` và ``run`` trong query chỉ để iframe nạp lại khi viewer
 *  được bật lại (viser bỏ query khi dựng địa chỉ websocket). */
function viewerProxyUrl(viewer: GpuViewerStatus): string {
  const query = new URLSearchParams({ run: viewer.run_id ?? "", port: String(viewer.port ?? "") });
  return `/api/gpu-viewer/proxy/?${query.toString()}`;
}

interface RenderCheck {
  ready: boolean;
  /** ``false``: approach của run không có checkpoint để render GPU (Instant NuRec). */
  supported?: boolean;
  checks: { id: string; ok: boolean; value: string | null }[];
}

export function ViewerPage({ runId }: { runId?: string }) {
  const { t } = useI18n();
  const live = useLive();
  const approaches = useApproaches();
  const host = useRef<HTMLDivElement>(null);
  const viewer = useRef<SplatViewer | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const runs = useApi<List<RunItem>>(`/api/runs?status=succeeded&include_assets=1&_=${live.tick}`);
  const splats = useApi<Splats>(runId ? `/api/runs/${seg(runId)}/splats?_=${live.manualRefresh}` : null);
  const videos = useApi<List<Video>>(runId ? `/api/runs/${seg(runId)}/videos?_=${live.manualRefresh}` : null);
  const renders = useApi<List<NovelRenderItem>>(runId ? `/api/runs/${seg(runId)}/renders?_=${live.manualRefresh}` : null);
  const [renderId, setRenderId] = useState("");
  const [rendered, setRendered] = useState<RenderedTrajectory | null>(null);
  const [trajectoryLoading, setTrajectoryLoading] = useState(false);
  const [trajectoryError, setTrajectoryError] = useState<string | null>(null);
  const [trajectoryStep, setTrajectoryStep] = useState(0);
  const [source, setSource] = useState<Source | null>(null);
  const [videoUrl, setVideoUrl] = useState<string>("");
  const [file, setFile] = useState<File | null>(null);
  const [up, setUp] = useState<UpAxis>("z");
  // Camera gốc của run (cameras.json): mở đúng góc của video, nút về góc camera, bám camera khi phát.
  const [cameras, setCameras] = useState<SceneCamera[] | null>(null);
  const [cameraIndex, setCameraIndex] = useState(0);
  // Xuất lại gói xem trước bản cũ (run train bằng code trước khi gói có trời, người, chỉnh màu).
  const [reexport, setReexport] = useState<{ state: "idle" | "running" | "error"; error?: string }>({ state: "idle" });
  // Camera khi phát: tự do, bám camera gốc đang chọn, hoặc đi theo đường novel (như video novel).
  // Mặc định bám camera gốc: ở "tự do" camera đứng yên ở khung 0 trong khi xe ghi hình đi mất vài
  // trăm mét, xe và người ra khỏi tầm nhìn, nên bấm phát trông như cảnh đứng yên. Tự kéo, xoay
  // camera thì chuyển sang tự do (onFly).
  const [path, setPath] = useState<CameraPath>("camera");
  // Ma trận chỉnh màu 3×4 của từng ảnh (khung, camera) trong gói xem trước.
  const [affine, setAffine] = useState<{ data: Float32Array; cameras: number } | null>(null);
  const follow = path !== "free" && (path !== "rendered" || rendered !== null);
  const setFollow = (value: boolean) => setPath(value ? "camera" : "free");
  const [sh, setSh] = useState(3);
  // Góc nhìn dọc người xem chọn (độ); null là theo camera gốc (thử nghiệm, ARCHITECTURE mục 2.13).
  const [fov, setFov] = useState<number | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [count, setCount] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [poses, setPoses] = useState<ActorPoses | null>(null);
  // Pose người theo khung trong gói (human_poses.json), để áp phiên bản chỉnh actor.
  const [humanTable, setHumanTable] = useState<PoseTable | null>(null);
  // Chỉnh actor (L3): phiên bản đang chỉnh và actor đang chọn.
  const [edit, setEdit] = useState<ActorEdit | null>(null);
  const [selectedActor, setSelectedActor] = useState<string | null>(null);
  const [editMode, setEditMode] = useState<EditMode>("whole");
  const [gizmoMode, setGizmoMode] = useState<GizmoMode>("translate");
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [webgl, setWebgl] = useState(true);
  // FPS thật của viewer trong trình duyệt, đọc mỗi nửa giây.
  const [rate, setRate] = useState<{ fps: number; idle: boolean } | null>(null);
  // Màn chọn nguồn: run đang chọn và file đã kéo vào, chưa mở cho tới khi bấm nút.
  const [pickRun, setPickRun] = useState<string>("");
  const [runSearch, setRunSearch] = useState("");
  const [exactEnabled, setExactEnabled] = useState(true);
  const [pickFile, setPickFile] = useState<File | null>(null);
  const [panel, setPanel] = useState<PanelState>(readPanel);
  const [fullscreen, setFullscreen] = useState(false);
  const full = useRef<HTMLDivElement>(null);
  // Đang xem (màn hình lớn) khi đã chọn run (qua URL) hoặc đã mở file; còn lại là màn chọn nguồn.
  const immersive = !!runId || (source === "file" && !!file);

  // Viewer chỉ tồn tại trong màn xem: tạo khi vào, trả context WebGL khi quay ra màn chọn.
  useEffect(() => {
    if (!immersive || !host.current) return;
    try {
      viewer.current = new SplatViewer(host.current);
      // Nhấp đúp bay tới một điểm thì thôi bám camera, nếu không camera bị kéo về ngay khung sau.
      viewer.current.onFly = () => setFollow(false);
    } catch {
      setWebgl(false);
    }
    return () => {
      viewer.current?.dispose();
      viewer.current = null;
    };
  }, [immersive]);

  useEffect(() => {
    const onChange = () => setFullscreen(!!full.current && document.fullscreenElement === full.current);
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);
  const toggleFullscreen = () => {
    if (document.fullscreenElement) void document.exitFullscreen();
    else void full.current?.requestFullscreen?.();
  };
  // Bấm icon của tab đang mở thì thu gọn, icon khác thì mở tab đó.
  const pickPanel = (tab: PanelTab) =>
    setPanel((current) => {
      const next: PanelState = current === tab ? "closed" : tab;
      try {
        window.localStorage.setItem(PANEL_KEY, next);
      } catch {
        // bộ nhớ trình duyệt bị chặn: chỉ không nhớ được lựa chọn
      }
      return next;
    });

  // Chọn sẵn mode tốt nhất mà run có: gói xem trước, rồi cảnh tĩnh, rồi video, cuối cùng Render GPU
  // (luôn chọn được để xem máy còn thiếu gì).
  useEffect(() => {
    if (!splats.data || !videos.data) return;
    setSource(splats.data.preview ? "preview" : splats.data.ply ? "ply" : videos.data.items.length ? "video" : "gpu");
    const first = preferredVideo(videos.data.items);
    setVideoUrl(first ? playableUrl(first) : "");
  }, [splats.data, videos.data, runId]); // runId: mở lại cùng run thì dữ liệu cache không đổi

  // Nạp nguồn đã chọn.
  useEffect(() => {
    const v = viewer.current;
    if (!v || !source) return;
    let alive = true;
    const run = async () => {
      setError(null);
      setCount(null);
      setPoses(null);
      setHumanTable(null);
      setAffine(null);
      setProgress(0);
      let sources: SplatSource[] = [];
      let actorIds: string[] = [];
      let loadedPoses: ActorPoses | null = null;
      let loadedCameras: SceneCamera[] | null = null;
      // Gộp chunk: lần đầu server ghép các scene.ply (khoảng 20 giây), lần sau trả ngay.
      const merged =
        source === "chunks" && splats.data?.chunk_group
          ? await post<{ ply: string; cameras: string }>(`/api/chunk-groups/${seg(splats.data.chunk_group)}/merge`)
          : null;
      if (!alive) return;
      const camerasUrl = merged?.cameras ?? splats.data?.cameras;
      if (source !== "file" && camerasUrl) {
        loadedCameras = await api<{ cameras: SceneCamera[] }>(camerasUrl)
          .then((data) => data.cameras)
          .catch(() => null);
      }
      if (source === "file" && file) {
        sources = [{ name: file.name, bytes: await file.arrayBuffer() }];
      } else if (merged) {
        sources = [{ name: "scene.ply", url: merged.ply }];
      } else if (source === "ply" && splats.data?.ply) {
        sources = [{ name: "scene.ply", url: splats.data.ply }];
      } else if (source === "preview" && splats.data?.preview) {
        const preview = splats.data.preview;
        const ext = preview.splat_format;
        if (preview.background_url) sources.push({ name: `background.${ext}`, url: preview.background_url });
        for (const [trackId, url] of Object.entries(preview.actor_urls)) if (url) sources.push({ name: trackId, url });
        actorIds = Object.keys(preview.actor_urls);
        if (preview.poses_url) loadedPoses = await api<ActorPoses>(preview.poses_url);
      }
      if (!sources.length) return;
      let total = await v.load(sources, actorIds, (fraction) => alive && setProgress(fraction));
      if (!alive || total === null) return;
      // Gói xem trước: cách làm mờ theo lúc train, trời, người uốn theo xương.
      const preview = source === "preview" ? splats.data?.preview : null;
      v.setAntialiased(preview?.antialiased ?? true);
      if (preview) {
        await v.setSky(preview.sky_url);
        const humans = Object.entries(preview.human_urls)
          .filter(([, urls]) => urls.splats && urls.skin)
          .map(([name, urls]) => ({ name, url: urls.splats as string, skinUrl: urls.skin as string }));
        if (preview.color_affine_url && loadedCameras?.length) {
          const buffer: ArrayBuffer = await (await fetch(preview.color_affine_url)).arrayBuffer();
          const data = new Float32Array(buffer);
          if (!alive) return;
          setAffine({ data, cameras: loadedCameras.length });
        }
        if (humans.length && preview.human_poses_url && preview.human_bones_url) {
          const [motion, bones] = await Promise.all([
            api<Omit<HumanMotion, "bones">>(preview.human_poses_url),
            fetch(preview.human_bones_url).then((response) => response.arrayBuffer()),
          ]);
          const added = await v.loadHumans(humans, { ...motion, bones: new Float32Array(bones) });
          if (!alive || added === null) return;
          setHumanTable({ track_ids: motion.track_ids, T_object_world: motion.T_object_world });
          total += added;
        }
      }
      // Trục lên: run của tool suy từ pose camera (hệ world DriveStudio tuỳ dataset: nuScenes -y,
      // Waymo z); file kéo thả đọc phần đầu PLY do tool ghi; file lạ thì đoán từ hình dạng cảnh
      // (mặt đất phẳng, nhà và cây mọc lên).
      const axis: UpAxis =
        source === "file" && file
          ? ((await headerUpAxis(file)) ?? v.estimateUpAxis() ?? "-y")
          : ((loadedCameras?.length ? upAxisFromCameras(loadedCameras) : null) ?? v.estimateUpAxis() ?? "z");
      if (!alive) return;
      v.setUpAxis(axis);
      setUp(axis);
      setCameras(loadedCameras);
      if (loadedCameras?.length) {
        const index = defaultCamera(loadedCameras);
        setCameraIndex(index);
        const camera = loadedCameras[index];
        v.setFovOverride(fovRef.current);
        v.setCameraPose(camera.c2w[0], camera.K[0], camera.width, camera.height);
      }
      v.setMaxSh(shRef.current);
      setCount(total);
      setProgress(null);
      if (loadedPoses) {
        setPoses(loadedPoses);
        setFrame(0);
        v.setPoses(loadedPoses.track_ids, loadedPoses.T_object_world[0] ?? []);
        v.setHumanFrame(0);
      }
    };
    run().catch((err) => alive && (setError(String(err)), setProgress(null)));
    return () => {
      alive = false;
    };
  }, [source, file, splats.data]);

  useEffect(() => viewer.current?.setUpAxis(up), [up]);
  useEffect(() => {
    if (!immersive) return;
    const timer = window.setInterval(() => setRate(viewer.current?.renderRate() ?? null), 500);
    return () => window.clearInterval(timer);
  }, [immersive]);
  // Bậc màu đọc qua ref khi tải xong: người dùng có thể đổi trong lúc file lớn đang tải.
  const shRef = useRef(sh);
  shRef.current = sh;
  useEffect(() => viewer.current?.setMaxSh(sh), [sh]);
  const fovRef = useRef(fov);
  fovRef.current = fov;
  useEffect(() => viewer.current?.setFovOverride(fov), [fov]);
  // Góc nhìn dọc của camera gốc đang chọn khi đưa K vào phép chiếu pinhole (fisheye ra khoảng 119°).
  const nativeFov = (() => {
    const camera = path === "rendered" ? rendered?.camera : cameras?.[cameraIndex];
    if (!camera) return DEFAULT_FOV;
    return Math.round((2 * Math.atan(camera.height / (2 * camera.K[0][4])) * 180) / Math.PI);
  })();
  // Tiêu cự (pixel) ứng với góc nhìn dọc, theo chiều cao ảnh lúc train của camera đang chọn: cùng đơn
  // vị với K trong cameras.json (image_02 KITTI-360: 700 px, fy 208). f = (H / 2) / tan(góc / 2).
  const focalText = (deg: number) => {
    const height = (path === "rendered" ? rendered?.camera : cameras?.[cameraIndex])?.height;
    if (!height) return `${deg}°`;
    const focal = height / 2 / Math.tan((deg * Math.PI) / 360);
    return `f ≈ ${Math.round(focal)} px · ${deg}°`;
  };
  // Bỏ chọn run (về "không chọn"): dọn cảnh của run cũ, trừ khi đang xem file kéo thả.
  useEffect(() => {
    if (runId || source === "file") return;
    viewer.current?.clear();
    setSource(null);
    setPoses(null);
    setCount(null);
    setPlaying(false);
  }, [runId]); // chỉ chạy khi đổi run, không chạy khi đổi nguồn xem
  // Chỉnh actor: danh sách actor của gói, phiên bản rỗng khi mở gói, pose đã áp phiên bản.
  const actorList = useApi<ActorList>(runId && source === "preview" && splats.data?.preview ? `/api/runs/${seg(runId)}/actors?_=${live.manualRefresh}` : null);
  useEffect(() => {
    setSelectedActor(null);
    setEdit(actorList.data ? emptyEdit(actorList.data.fingerprint, actorList.data.items.map((item) => item.track_id)) : null);
  }, [actorList.data]);
  const editedPoses = useMemo(() => (poses && edit ? applyActorEdit(edit, poses) : null), [poses, edit]);
  const editedHumans = useMemo(() => (humanTable && edit ? applyActorEdit(edit, humanTable) : null), [humanTable, edit]);
  const actorErrors = useMemo(() => ({ ...(editedPoses?.errors ?? {}), ...(editedHumans?.errors ?? {}) }), [editedPoses, editedHumans]);
  /** Pose xe theo khung để vẽ: đã áp phiên bản nếu có. */
  const poseTable = editedPoses?.table.T_object_world ?? poses?.T_object_world ?? null;
  const poseTableRef = useRef(poseTable);
  poseTableRef.current = poseTable;
  useEffect(() => {
    viewer.current?.setHumanPoses(editedHumans?.table.T_object_world ?? null);
    if (!playing) viewer.current?.setHumanFrame(frameRef.current);
  }, [editedHumans]);
  // Đứng yên (kéo thanh khung): đặt đúng pose của khung số nguyên.
  useEffect(() => {
    if (poses && poseTable && !playing) {
      viewer.current?.setPoses(poses.track_ids, poseTable[frame] ?? []);
      viewer.current?.setHumanFrame(frame);
    }
  }, [frame, poses, poseTable, playing]);
  // Track có mặt ở khung đang xem theo bản ghi (actor đang ẩn vẫn tính là có mặt).
  const presentActors = useMemo(() => {
    const out = new Set<string>();
    for (const table of [poses, humanTable]) table?.track_ids.forEach((id, i) => table.T_object_world[frame]?.[i] && out.add(id));
    return out;
  }, [poses, humanTable, frame]);
  useEffect(() => viewer.current?.selectActor(selectedActor), [selectedActor]);
  const setActorState = (trackId: string, state: ActorState) => setEdit((current) => (current ? withState(current, trackId, state) : current));
  const resetActor = (trackId: string) => setEdit((current) => (current ? withoutActor(current, trackId) : current));
  // Click vào cảnh chọn actor chỉ khi tab Actor đang mở (lúc khác click không làm gì như trước).
  const actorsOpen = panel === "actors" && source === "preview" && !!actorList.data && !!edit;
  useEffect(() => {
    const v = viewer.current;
    if (!v) return;
    v.onPickActor = actorsOpen ? (trackId) => setSelectedActor(trackId) : undefined;
    if (!actorsOpen) setSelectedActor(null);
  }, [actorsOpen, immersive]);
  // Gizmo: kéo/xoay actor đang chọn ở khung đang xem; thả thì tạo/sửa điểm mốc ở khung đó.
  const editModeRef = useRef(editMode);
  editModeRef.current = editMode;
  const selectedEntry = selectedActor ? edit?.actors?.[selectedActor] : undefined;
  const selectedEditable = !!selectedActor && !!actorList.data?.items.find((a) => a.track_id === selectedActor)?.editable && (selectedEntry?.state ?? "visible") === "visible";
  useEffect(() => {
    const v = viewer.current;
    if (!v) return;
    v.onGizmoCommit = (trackId, pose) => setEdit((current) => (current ? withKey(current, trackId, frameRef.current, pose, editModeRef.current === "whole") : current));
    v.attachGizmo(actorsOpen && !playing && selectedEditable ? selectedActor : null, gizmoMode);
  }, [actorsOpen, playing, selectedActor, selectedEditable, gizmoMode, immersive]);
  // Quỹ đạo cũ (mờ) và mới (sáng) của actor đang chọn.
  useEffect(() => {
    const v = viewer.current;
    if (!v) return;
    const column = (table: PoseTable | null | undefined, id: string) => {
      const index = table?.track_ids.indexOf(id) ?? -1;
      return table && index >= 0 ? table.T_object_world.map((row) => row[index]) : null;
    };
    if (!actorsOpen || !selectedActor) return v.setTrajectories(null, null);
    const recorded = column(poses, selectedActor) ?? column(humanTable, selectedActor);
    const edited = column(editedPoses?.table, selectedActor) ?? column(editedHumans?.table, selectedActor);
    const keys = (selectedEntry?.keys ?? []).map((key) => key.frame);
    v.setTrajectories(recorded, keys.length ? edited : null, keys);
  }, [actorsOpen, selectedActor, poses, humanTable, editedPoses, editedHumans, selectedEntry]);

  const openFile = (picked: File | undefined) => {
    if (!picked) return;
    setFile(picked);
    setSource("file");
    setCameras(null);
    setFollow(false);
  };

  // Mỗi lần chọn chỉ đọc file của lần render đó. Bỏ kết quả request cũ khi đổi lựa chọn/run.
  useEffect(() => {
    setRenderId("");
    setRendered(null);
    setTrajectoryError(null);
    setPlaying(false);
    setPath("camera");
  }, [runId]);
  useEffect(() => {
    let alive = true;
    setRendered(null);
    setTrajectoryError(null);
    setTrajectoryLoading(false);
    if (path !== "rendered" || !renderId || !cameras?.length) return;
    const item = renders.data?.items.find((item) => item.render_id === renderId);
    if (!item) return;
    setPlaying(false);
    setTrajectoryLoading(true);
    api<Trajectory>(item.trajectory_url)
      .then((data) => {
        if (!alive) return;
        const trajectory = readRenderedTrajectory(data, cameras);
        setRendered(trajectory);
        setTrajectoryStep(0);
        setFrame(trajectory.frames[0]);
        setFov(null);
      })
      .catch(() => alive && setTrajectoryError(t("viewer.trajectory.error")))
      .finally(() => alive && setTrajectoryLoading(false));
    return () => { alive = false; };
  }, [path, renderId, cameras, renders.data]);

  // Về đúng góc của camera gốc ở khung đang xem; khi "bám camera", tự đi theo khung lúc phát.
  // Đường novel dùng nội tham số của camera đầu tiên, như DriveStudio render video novel.
  const novel = useMemo<SceneCamera | null>(
    () => (cameras?.length ? { ...cameras[0], name: "novel", c2w: novelTrajectory(cameras[0].c2w) } : null),
    [cameras],
  );
  const activeTrajectory = path === "rendered" ? rendered : null;
  const camera = activeTrajectory?.camera ?? (path === "novel" && novel ? novel : cameras?.[cameraIndex]);
  const goToCamera = (at: number = frame) => {
    if (!camera) return;
    const index = Math.min(activeTrajectory ? Math.round(trajectoryStep) : at, camera.c2w.length - 1);
    viewer.current?.setCameraPose(camera.c2w[index], camera.K[index], camera.width, camera.height);
  };
  // "Căn lại": về đúng góc lúc mới mở (camera mặc định, ở khung đang xem); không có camera gốc (file
  // kéo thả) thì nhìn bao quát cả cảnh.
  const recenter = () => {
    if (!cameras?.length) return viewer.current?.frameAll();
    const index = defaultCamera(cameras);
    setPath("camera");
    setCameraIndex(index);
    const start = cameras[index];
    const at = Math.min(frame, start.c2w.length - 1);
    viewer.current?.setCameraPose(start.c2w[at], start.K[at], start.width, start.height);
  };
  useEffect(() => {
    if (follow && !playing) goToCamera(frame);
  }, [frame, path, cameraIndex, playing, rendered, trajectoryStep]); // goToCamera đọc state mới nhất mỗi lần render

  // Đang phát: mỗi khung hình của trình duyệt đặt xe (và camera, khi bám camera) ở vị trí nội suy
  // giữa hai khung dữ liệu liền nhau, nên chuyển động liền thay vì nhảy 10 lần mỗi giây. Thanh
  // khung chỉ cập nhật khi qua khung số nguyên mới. Ảnh giữa hai khung là ảnh nội suy, không phải
  // ảnh camera thật; muốn so với ảnh gốc thì dừng ở một khung.
  const followRef = useRef(follow);
  followRef.current = follow;
  const cameraRef = useRef(camera);
  cameraRef.current = camera;
  const trajectoryStepRef = useRef(trajectoryStep);
  trajectoryStepRef.current = trajectoryStep;
  const playbackFrames = activeTrajectory?.frames.length ?? Math.max(
    cameras?.[cameraIndex]?.c2w.length ?? 0,
    poses?.T_object_world.length ?? 0,
    humanTable?.T_object_world.length ?? 0,
  );
  const seekPlayback = (step: number) => {
    setPlaying(false);
    const at = Math.max(0, Math.min(playbackFrames - 1, step));
    if (activeTrajectory) { setTrajectoryStep(at); setFrame(activeTrajectory.frames[at]); }
    else setFrame(at);
  };
  const focusActor = (trackId: string) => {
    const center = viewer.current?.actorCenter(trackId);
    if (center) { setPlaying(false); setPath("free"); viewer.current?.flyTo(center); }
  };
  // Chọn actor trong danh sách: bay camera tới actor và hiện hộp viền; actor vắng ở khung đang xem
  // thì nhảy tới khung đầu nó có mặt trước, bay khi pose khung đó đã nạp (presentActors đổi).
  const pendingFocus = useRef<string | null>(null);
  const selectFromList = (trackId: string | null) => {
    setSelectedActor(trackId);
    pendingFocus.current = trackId;
    if (!trackId || presentActors.has(trackId)) return;
    const first = actorList.data?.items.find((actor) => actor.track_id === trackId)?.frames?.[0];
    if (first == null) return;
    setPlaying(false);
    setPath("free");
    setFrame(first);
  };
  useEffect(() => {
    const id = pendingFocus.current;
    if (!id || id !== selectedActor || !presentActors.has(id)) return;
    // Chờ một nhịp để viewer đặt pose khung mới trước khi lấy tâm hộp.
    const handle = window.setTimeout(() => {
      pendingFocus.current = null;
      viewer.current?.selectActor(id);
      focusActor(id);
    }, 60);
    return () => window.clearTimeout(handle);
  }, [presentActors, selectedActor]);
  const showOverview = () => { setPlaying(false); setPath("free"); viewer.current?.frameAll(); };
  const frameRef = useRef(frame);
  frameRef.current = frame;
  useEffect(() => {
    if (!playing || playbackFrames < 2) return;
    const last = playbackFrames - 1;
    const start = activeTrajectory ? trajectoryStepRef.current : frameRef.current;
    let time = start >= last ? 0 : start;
    let previous = performance.now();
    let handle = 0;
    const tick = (now: number) => {
      // Mốc giờ của requestAnimationFrame là lúc khung hình bắt đầu, có thể sớm hơn
      // performance.now() lấy ngay trước đó: không cho thời gian lùi, nếu không khung đầu thành −1
      // (c2w[−1] không có, setCameraPose ném lỗi và vòng phát dừng hẳn).
      time += (Math.max(0, now - previous) / 1000) * (activeTrajectory?.fps ?? PLAYBACK_FPS);
      previous = Math.max(previous, now);
      if (time > last) time = 0;
      const index = Math.floor(time);
      const next = Math.min(index + 1, last);
      const alpha = time - index;
      const sceneTime = activeTrajectory ? trajectorySceneFrame(activeTrajectory, time) : time;
      const sceneIndex = Math.floor(sceneTime);
      const sceneNext = Math.ceil(sceneTime);
      const table = poseTableRef.current;
      if (poses && table) viewer.current?.setPoses(poses.track_ids, table[sceneIndex] ?? [], table[sceneNext] ?? [], sceneTime - sceneIndex);
      viewer.current?.setHumanFrame(sceneIndex, sceneNext, sceneTime - sceneIndex);
      const cam = cameraRef.current;
      if (followRef.current && cam) {
        const a = Math.min(index, cam.c2w.length - 1);
        const b = Math.min(next, cam.c2w.length - 1);
        viewer.current?.setCameraPose(cam.c2w[a], cam.K[a], cam.width, cam.height, cam.c2w[b], alpha);
      }
      if (activeTrajectory && index !== trajectoryStepRef.current) setTrajectoryStep(index);
      if (sceneIndex !== frameRef.current) setFrame(sceneIndex);
      handle = requestAnimationFrame(tick);
    };
    handle = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(handle);
  }, [playing, poses, activeTrajectory, playbackFrames]);

  // Camera quyết định ma trận chỉnh màu: camera đang chọn, hoặc camera đầu (đường novel dựng từ đó).
  const colorCamera = activeTrajectory?.sourceCameraIndex ?? (path === "novel" ? 0 : cameraIndex);
  // Checkpoint gốc không chứa bản chỉnh actor: ảnh GPU không được phủ lên gizmo hoặc bản chỉnh.
  const changedActors = hasActorChanges(edit);
  const exactActive = source === "preview" && exactEnabled && !actorsOpen && !changedActors;
  const exact = useExactFrame(viewer, runId, exactActive, frame, playing, colorCamera);
  useEffect(() => {
    const v = viewer.current;
    if (!v) return;
    if (!affine) return v.setColorAffine(null);
    const frames = affine.data.length / (affine.cameras * 12);
    const offset = (Math.min(frame, frames - 1) * affine.cameras + Math.min(colorCamera, affine.cameras - 1)) * 12;
    v.setColorAffine(affine.data.subarray(offset, offset + 12));
  }, [affine, frame, colorCamera]);
  // Tiến trình GPU (viewer của Render GPU, frame server của Kết hợp) giữ model trong VRAM: tắt khi
  // rời chế độ, rời trang hay đóng tab, để GPU nhỏ (4 GB) còn chỗ cho lần bật sau.
  useEffect(() => {
    const kind = source === "gpu" ? "viewer" : exactActive ? "frames" : null;
    if (!kind) return;
    const stop = () => void fetch(`/api/gpu-viewer?kind=${kind}`, { method: "DELETE", keepalive: true }).catch(() => undefined);
    window.addEventListener("pagehide", stop);
    return () => {
      window.removeEventListener("pagehide", stop);
      stop();
    };
  }, [source, exactActive]);
  const stalePreview = source === "preview" && !!splats.data?.preview && splats.data.preview.schema_version !== PREVIEW_SCHEMA;
  const startReexport = async () => {
    if (!runId) return;
    setReexport({ state: "running" });
    try {
      await post(`/api/runs/${seg(runId)}/export`, { kind: "preview" });
    } catch (err) {
      setReexport({ state: "error", error: asApiError(err).message });
    }
  };
  // Đang xuất lại: hỏi lại gói tới khi đúng phiên bản (khi đó cảnh tự nạp lại), quá lâu thì báo lỗi.
  useEffect(() => {
    if (reexport.state !== "running") return;
    if (!stalePreview) return setReexport({ state: "idle" });
    const started = Date.now();
    const timer = window.setInterval(() => {
      if (Date.now() - started > REEXPORT_TIMEOUT_MS) setReexport({ state: "error", error: t("viewer.stale.timeout") });
      else splats.reload();
    }, REEXPORT_POLL_MS);
    return () => window.clearInterval(timer);
  }, [reexport.state, stalePreview]);
  useEffect(() => setReexport({ state: "idle" }), [runId]);
  const splatMode = !!source && SPLAT_SOURCES.includes(source);
  const loading = !!runId && !source && !splats.error;
  const videoItems = videos.data?.items ?? [];
  const hasAnyAsset = (run: RunItem) =>
    !run.assets || run.assets.preview || run.assets.ply || run.assets.video || run.assets.checkpoint;
  const doneRuns = [...(runs.data?.items ?? [])].sort((a, b) => {
    const availDiff = Number(hasAnyAsset(b)) - Number(hasAnyAsset(a));
    if (availDiff !== 0) return availDiff;
    return (b.created_utc ?? "").localeCompare(a.created_utc ?? "");
  });
  const matchingRuns = doneRuns.filter((run) => `${run.run_id} ${run.scene_id} ${run.approach.approach_id}`.toLowerCase().includes(runSearch.toLowerCase().trim()));
  const chosenRun = matchingRuns.some((run) => run.run_id === pickRun) ? pickRun : matchingRuns[0]?.run_id || "";

  const openPicked = () => {
    if (!pickFile) return;
    openFile(pickFile);
  };
  const leave = () => {
    if (document.fullscreenElement) void document.exitFullscreen();
    setPlaying(false);
    setFile(null);
    setSource(null);
    setCameras(null);
    setFollow(true); // run mở sau lại bám camera gốc như mặc định
    if (runId) go({ page: "viewer" });
  };

  // Màn 1: chọn nguồn. Chọn run hoặc kéo file vào trước, bấm nút mới mở màn xem.
  if (!immersive) {
    return (
      <div className="page page-viewer-launch">
        <PageHead title={t("viewer.page.title")} info={t("viewer.page.lede")} />
        <div className="viewer-launch">
          <Panel title={t("viewer.launch.run_title")}>
            <div className="stack" style={{ gap: 14 }}>
              <p className="small muted">{t("viewer.launch.run_text")}</p>
              <ErrorBox error={runs.error} />
              {runs.data && doneRuns.length === 0 && <p className="small muted">{t("viewer.launch.no_runs")}</p>}
              {doneRuns.length > 0 && <label className="viewer-search">
                <Search size={16} aria-hidden="true" />
                <input type="search" value={runSearch} onChange={(event) => setRunSearch(event.target.value)} placeholder={t("viewer.launch.search")} aria-label={t("viewer.launch.search")} />
              </label>}
              {doneRuns.length > 0 && matchingRuns.length === 0 && <p className="small muted">{t("viewer.launch.no_matches")}</p>}
              {matchingRuns.length > 0 && (
                <div className="launch-runs" role="radiogroup" aria-label={t("viewer.field.run")}>
                  {matchingRuns.map((run) => {
                    const a = run.assets;
                    const anyLocal = hasAnyAsset(run);
                    return (
                      <button
                        key={run.run_id}
                        type="button"
                        role="radio"
                        aria-checked={chosenRun === run.run_id}
                        className={chosenRun === run.run_id ? "active" : undefined}
                        style={anyLocal ? undefined : { opacity: 0.65 }}
                        onClick={() => setPickRun(run.run_id)}
                        onDoubleClick={() => go({ page: "viewer", runId: run.run_id })}
                      >
                        <b className="ellipsis">{run.scene_id}</b>
                        <span className="small muted ellipsis">
                          {approaches?.[run.approach.approach_id]?.name ?? run.approach.approach_id}
                          {run.approach.preset ? ` / ${run.approach.preset}` : ""}
                        </span>
                        <span className="small muted id ellipsis">{run.run_id}</span>
                        {a && (
                          <span className="row wrap" style={{ gap: 5, marginTop: 4 }}>
                            {a.preview && <span className="tag go">{t("viewer.asset.preview")}</span>}
                            {a.sky && <span className="tag" title={t("viewer.asset.sky_hint")}>{t("viewer.asset.sky")}</span>}
                            {a.ply && <span className="tag">{t("viewer.asset.ply")}</span>}
                            {a.video && <span className="tag">{t("viewer.asset.video")}</span>}
                            {a.checkpoint && <span className="tag">{t("viewer.asset.checkpoint")}</span>}
                            {!anyLocal && <span className="tag warn">{t("viewer.asset.none")}</span>}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              )}
              <div className="row">
                <button className="btn primary" disabled={!chosenRun} onClick={() => go({ page: "viewer", runId: chosenRun })}>
                  <Box size={17} />
                  {t("viewer.launch.open_run")}
                </button>
              </div>
            </div>
          </Panel>
          <div
            className={`launch-drop${dragging ? " dragging" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              setPickFile(e.dataTransfer.files[0] ?? null);
            }}
          >
            <Panel title={t("viewer.launch.file_title")}>
              <div className="stack" style={{ gap: 14 }}>
                <div className="drop">
                  <div className="launch-illo">
                    <RoadScene width={210} />
                  </div>
                  <FileUp size={24} />
                  <span className="small">{t("viewer.drop.text")}</span>
                  <button className="btn sm" onClick={() => fileInput.current?.click()}>
                    {t("viewer.drop.button")}
                  </button>
                  <input ref={fileInput} type="file" accept={ACCEPT} hidden onChange={(e) => setPickFile(e.target.files?.[0] ?? null)} />
                  {pickFile && (
                    <span className="small id ellipsis" style={{ maxWidth: "100%" }}>
                      {pickFile.name} · {formatBytes(pickFile.size)}
                    </span>
                  )}
                </div>
                <div className="row">
                  <button className="btn primary" disabled={!pickFile} onClick={openPicked}>
                    <Box size={17} />
                    {t("viewer.launch.open_file")}
                  </button>
                </div>
              </div>
            </Panel>
          </div>
        </div>
      </div>
    );
  }

  // Màn 2: xem. Cảnh chiếm cả vùng nội dung; mọi thanh phụ nằm nổi, trong suốt, bên trong cảnh.
  const title = source === "file" && file ? file.name : runId;
  // Tab "Thông tin" chỉ có khi đang xem một run (file kéo thả không có cấu hình, kết quả đo).
  const panelTabs: { tab: PanelTab; icon: typeof Info }[] = [
    { tab: "controls", icon: SlidersHorizontal },
    ...(source === "preview" && actorList.data && edit ? [{ tab: "actors" as PanelTab, icon: CarFront }] : []),
    ...(runId ? [{ tab: "info" as PanelTab, icon: Info }] : []),
  ];
  const editing = source === "preview" && !!actorList.data && !!edit;
  const activePanel: PanelTab | null = panel === "closed" ? null : panelTabs.some((item) => item.tab === panel) ? panel : "controls";
  return (
    <div
      ref={full}
      className={`viewer-full${dragging ? " dragging" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragging(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        openFile(e.dataTransfer.files[0]);
      }}
    >
      <div className="viewer-stage" ref={host} />
      {source === "preview" && ["unavailable", "error"].includes(exact.state) && <div className="viewer-fallback" role="status" title={exact.error ?? undefined}>
        {t(exact.state === "error" ? "workspace.viewer.error" : "workspace.viewer.fallback")}
      </div>}
      {exactActive && exact.image && <img className="exact-frame" src={exact.image} alt="" />}
      {source === "video" && videoUrl && (
        <div className="viewer-overlay">
          <video key={videoUrl} src={videoUrl} controls autoPlay loop muted />
        </div>
      )}
      {source === "gpu" && runId && (
        <div className="viewer-overlay">
          <RenderCheckPanel runId={runId} hasVideo={videoItems.length > 0} />
        </div>
      )}
      {!webgl && (
        <div className="viewer-empty">
          <div className="box">{t("viewer.no_webgl")}</div>
        </div>
      )}
      {loading && (
        <div className="viewer-empty">
          <div className="box">{t("viewer.hud.preparing")}</div>
        </div>
      )}

      <div className="vbar vbar-left glass">
        <button className="btn sm ghost" onClick={leave} title={t("viewer.launch.back")}>
          <ArrowLeft size={16} />
          <span className="hide-narrow">{t("viewer.launch.back")}</span>
        </button>
        <b className="id ellipsis vtitle" title={title ?? undefined}>
          {title}
        </b>
        <button className="btn icon sm ghost" onClick={toggleFullscreen} aria-label={t(fullscreen ? "viewer.hud.exit_fullscreen" : "viewer.hud.fullscreen")} title={t(fullscreen ? "viewer.hud.exit_fullscreen" : "viewer.hud.fullscreen")}>
          {fullscreen ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
        </button>
      </div>

      {splatMode && (
        <div className="vbar vbar-right">
          {progress !== null && <span className="tag glass">{t("viewer.hud.loading", { percent: Math.round(progress * 100) })}</span>}
          {count !== null && <span className="tag glass">{t("viewer.hud.count", { count: count.toLocaleString() })}</span>}
          {count !== null && rate && (
            <span className="tag glass fps" title={t("viewer.hud.fps_hint")}>
              {rate.idle ? t("viewer.hud.fps_idle") : t("viewer.hud.fps", { fps: rate.fps })}
            </span>
          )}
          {poses && <span className="tag glass">{t("viewer.hud.actors", { count: poses.track_ids.length })}</span>}
          {source === "preview" && ["loading", "rendering", "ready"].includes(exact.state) && (
            <span className="tag glass" title={t("viewer.exact.hint")}>
              {t(`viewer.exact.${exact.state}`, { ms: exact.renderMs ?? "–" })}
            </span>
          )}
          {stalePreview && (
            <button
              className="btn sm glass"
              onClick={() => void startReexport()}
              disabled={reexport.state === "running"}
              title={reexport.state === "error" ? t("viewer.stale.error", { error: reexport.error ?? "" }) : t("viewer.stale.hint")}
            >
              {t(reexport.state === "running" ? "viewer.stale.running" : reexport.state === "error" ? "viewer.stale.retry" : "viewer.stale.button")}
            </button>
          )}
          <button className="btn sm glass" onClick={showOverview} title={t("viewer.overview.hint")}>
            <Maximize2 size={16} />{t("viewer.overview")}
          </button>
          <button className="btn sm glass" onClick={recenter} title={t("viewer.hud.recenter_hint")}>
            <Crosshair size={16} />
            {t("viewer.hud.recenter")}
          </button>
        </div>
      )}

      <nav className="vrail glass" aria-label={t("viewer.panel.rail")}>
        {panelTabs.map(({ tab, icon: Icon }) => (
          <button
            key={tab}
            type="button"
            className={`btn sm ghost${activePanel === tab ? " active" : ""}`}
            aria-pressed={activePanel === tab}
            aria-label={t(`viewer.panel.${tab}`)}
            title={t(activePanel === tab ? "viewer.panel.collapse" : `viewer.panel.${tab}`)}
            onClick={() => pickPanel(tab)}
          >
            <Icon size={17} /><span>{t(`viewer.panel.${tab}`)}</span>
          </button>
        ))}
      </nav>
      {/* Tab Actor giữ mount khi thu gọn hay sang tab khác: phiên bản đang mở và nháp không bị mất. */}
      {(activePanel || editing) && (
        <aside className="vpanel glass" hidden={!activePanel} aria-label={t(`viewer.panel.${activePanel ?? "actors"}`)}>
          <header>
            <b>{t(`viewer.panel.${activePanel ?? "actors"}`)}</b>
            <button className="btn icon sm ghost" aria-label={t("viewer.panel.collapse")} title={t("viewer.panel.collapse")} onClick={() => activePanel && pickPanel(activePanel)}><X size={16} /></button>
          </header>
          {activePanel === "controls" && (
          <div className="vpanel-body viewer-controls">
            <ErrorBox error={splats.error} />
            {runId && splats.data && (
              <section className="viewer-control-group field">
                <span>
                  {t("viewer.field.source")}
                  <InfoTip>{t("viewer.mode.hint")}</InfoTip>
                </span>
                <div className="mode-list compact" role="radiogroup" aria-label={t("viewer.field.source")}>
                  {(
                    [
                      ["preview", !!splats.data.preview],
                      ["ply", !!splats.data.ply],
                      ...(splats.data.chunk_group ? [["chunks", true]] : []),
                      ["video", videoItems.length > 0],
                      ["gpu", splats.data.gpu !== false],
                    ] as [Source, boolean][]
                  ).map(([value, available]) => (
                    <button
                      key={value}
                      type="button"
                      role="radio"
                      aria-checked={source === value}
                      className={source === value ? "active" : undefined}
                      disabled={!available}
                      title={available ? t(`viewer.mode.${value}.sub`) : t(`viewer.mode.${value}.missing`)}
                      onClick={() => { setPlaying(false); setSource(value); }}
                    >
                      <b>{t(`viewer.mode.${value}`)}</b>
                      <span className="small muted">{available ? t(`viewer.mode.${value}.sub`) : t(`viewer.mode.${value}.missing`)}</span>
                    </button>
                  ))}
                </div>
              </section>
            )}
            {source === "video" && videoItems.length > 1 && (
              <label className="field">
                <span>{t("viewer.field.video")}</span>
                <select value={videoUrl} onChange={(e) => setVideoUrl(e.target.value)}>
                  {videoItems.map((v) => (
                    <option key={v.url} value={playableUrl(v)}>
                      {v.name}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {splatMode && (
              <>
                {cameras && cameras.length > 0 && (
                  <section className="viewer-control-group field">
                    <h3>{t("viewer.section.camera")}</h3>
                    <span>
                      {t("viewer.field.camera")}
                      <InfoTip>{t("viewer.field.camera_hint")}</InfoTip>
                    </span>
                    <select value={cameraIndex} onChange={(e) => { setPath("camera"); setCameraIndex(Number(e.target.value)); }} aria-label={t("viewer.field.camera")}>
                        {cameras.map((item, index) => (
                          <option key={item.name} value={index}>
                            {item.name}
                          </option>
                        ))}
                    </select>
                    <div className="row wrap" style={{ gap: 8 }}>
                      <button className="btn sm" onClick={() => goToCamera()}>
                        <VideoIcon size={15} />
                        {t("viewer.camera.go")}
                      </button>
                    </div>
                    <span className="row" style={{ gap: 4 }}>
                      {t("viewer.camera.path")}
                      <InfoTip>{t("viewer.camera.path_hint")}</InfoTip>
                    </span>
                    <div className="viewer-camera-path">
                      <Segmented<CameraPath>
                        label={t("viewer.camera.path")}
                        value={path}
                        onChange={(value) => { setPlaying(false); setPath(value); }}
                        options={[
                          { value: "free", label: t("viewer.camera.path.free") },
                          { value: "camera", label: t("viewer.camera.path.camera") },
                          { value: "novel", label: t("viewer.camera.path.novel") },
                          { value: "rendered", label: t("viewer.camera.path.rendered") },
                        ]}
                      />
                    </div>
                    {path === "rendered" && (
                      <div className="viewer-trajectory">
                        <label className="field">
                          <span className="row" style={{ gap: 4 }}>{t("viewer.trajectory.select")}<InfoTip>{t("viewer.trajectory.hint")}</InfoTip></span>
                          <select disabled={!renders.data?.items.length} value={renderId} onChange={(event) => { setPlaying(false); setRenderId(event.target.value); }} aria-label={t("viewer.trajectory.select")}>
                            <option value="">{t("viewer.trajectory.select")}</option>
                            {renders.data?.items.map((item) => (
                              <option key={item.render_id} value={item.render_id}>{item.name || item.render_id}</option>
                            ))}
                          </select>
                        </label>
                        {(renders.loading || trajectoryLoading) && (
                          <div className="viewer-trajectory-status" role="status"><LoaderCircle size={16} className="spin" /><span>{t("viewer.trajectory.loading")}</span></div>
                        )}
                        {!renders.loading && !renders.error && renders.data?.items.length === 0 && (
                          <Note>
                            <div className="stack" style={{ gap: 10 }}>
                              <span>{t("viewer.trajectory.empty")}</span>
                              {runId && <button className="btn sm" onClick={() => go({ page: "run", runId })}>{t("viewer.trajectory.create")}</button>}
                            </div>
                          </Note>
                        )}
                        {trajectoryError && <Note kind="error">{trajectoryError}</Note>}
                        {renders.error && <ErrorBox error={renders.error} />}
                      </div>
                    )}
                  </section>
                )}
                <details className="viewer-control-group viewer-advanced">
                  <summary>{t("viewer.section.display")}</summary>
                  <div className="viewer-detail-content">
                <div className="field">
                  <span>
                    {t("viewer.field.fov")}
                    <InfoTip>{t("viewer.field.fov_hint")}</InfoTip>
                  </span>
                  <div className="row" style={{ gap: 8 }}>
                    <input
                      type="range"
                      min={FOV_MIN}
                      max={FOV_MAX}
                      step={1}
                      value={Math.min(FOV_MAX, Math.max(FOV_MIN, fov ?? nativeFov))}
                      onChange={(e) => setFov(Number(e.target.value))}
                      aria-label={t("viewer.field.fov")}
                    />
                    <span className="small">{focalText(fov ?? nativeFov)}</span>
                  </div>
                  <label className="row small" style={{ gap: 6 }}>
                    <input
                      type="checkbox"
                      checked={fov === null}
                      onChange={(e) => setFov(e.target.checked ? null : Math.min(FOV_MAX, Math.max(FOV_MIN, nativeFov)))}
                    />
                    {t("viewer.fov.native")}
                  </label>
                </div>
                <div className="field">
                  <span>
                    {t("viewer.field.up")}
                    <InfoTip>{t("viewer.field.up_hint")}</InfoTip>
                  </span>
                  <Segmented<UpAxis>
                    label={t("viewer.field.up")}
                    value={up}
                    onChange={setUp}
                    options={[
                      { value: "z", label: "Z+" },
                      { value: "-z", label: "Z−" },
                      { value: "y", label: "Y+" },
                      { value: "-y", label: "Y−" },
                      { value: "x", label: "X+" },
                      { value: "-x", label: "X−" },
                    ]}
                  />
                </div>
                <div className="field">
                  <span>
                    {t("viewer.field.sh")}
                    <InfoTip>{t("viewer.field.sh_hint")}</InfoTip>
                  </span>
                  <Segmented<number> label={t("viewer.field.sh")} value={sh} onChange={setSh} options={[0, 1, 2, 3].map((n) => ({ value: n, label: String(n) }))} />
                </div>
                  </div>
                </details>
                {source === "preview" && <section className="viewer-control-group field">
                  <h3>{t("viewer.section.quality")}</h3>
                  <label className="viewer-toggle">
                    <input type="checkbox" checked={exactEnabled} disabled={changedActors} onChange={(event) => setExactEnabled(event.target.checked)} />
                    <span>{t("viewer.exact.toggle")}</span>
                  </label>
                  <p className="small muted">{t(changedActors ? "viewer.exact.edited" : "viewer.exact.toggle_hint")}</p>
                </section>}
                <details className="viewer-control-group viewer-advanced">
                  <summary>{t("viewer.section.navigation")}</summary>
                  <p className="small muted">{t("viewer.navigation.hint")}</p>
                </details>
              </>
            )}
          </div>
          )}
          {editing && actorList.data && edit && runId && (
            <div className="vpanel-body" hidden={activePanel !== "actors"}>
              <ActorPanel
                actors={actorList.data.items}
                edit={edit}
                schemaVersion={actorList.data.schema_version}
                selected={selectedActor}
                present={presentActors}
                errors={actorErrors}
                onSelect={selectFromList}
                onFocus={focusActor}
                onState={setActorState}
                onReset={resetActor}
                frame={frame}
                mode={editMode}
                gizmo={gizmoMode}
                playing={playing}
                onMode={setEditMode}
                onGizmo={setGizmoMode}
                onGoFrame={(value) => { setPlaying(false); setFrame(value); }}
                onRemoveKey={(trackId, at) => setEdit((current) => (current ? withoutKey(current, trackId, at) : current))}
              />
              <EditVersionBar
                runId={runId}
                fingerprint={actorList.data.fingerprint}
                trackIds={actorList.data.items.map((item) => item.track_id)}
                edit={edit}
                onLoad={(next) => setEdit(next)}
                getCanvas={() => host.current?.querySelector("canvas") ?? null}
                setPlaying={setPlaying}
                cameraPath={path}
              />
            </div>
          )}
          {activePanel === "actors" && actorList.error && (
            <div className="vpanel-body">
              <ErrorBox error={actorList.error} />
            </div>
          )}
          {activePanel === "info" && runId && (
            <div className="vpanel-body">
              <RunInfo runId={runId} />
            </div>
          )}
        </aside>
      )}

      {error && (
        <div className="viewer-error">
          <Note kind="error">{error}</Note>
        </div>
      )}
      {splatMode && playbackFrames > 1 && (
        <div className="hud-bottom glass">
          <button className="btn icon sm" disabled={path === "rendered" && !activeTrajectory} onClick={() => setPlaying((p) => !p)} aria-label={t(playing ? "scene.frames.pause" : "scene.frames.play")}>
            {playing ? <Pause size={18} /> : <Play size={18} />}
          </button>
          <button className="btn icon sm ghost" disabled={(activeTrajectory ? trajectoryStep : frame) === 0} onClick={() => seekPlayback((activeTrajectory ? trajectoryStep : frame) - 1)} aria-label={t("viewer.timeline.previous")} title={t("viewer.timeline.previous")}><StepBack size={17} /></button>
          <input type="range" min={0} max={playbackFrames - 1} value={activeTrajectory ? trajectoryStep : frame} onChange={(e) => seekPlayback(Number(e.target.value))} aria-label={t("viewer.hud.frame")} />
          <button className="btn icon sm ghost" disabled={(activeTrajectory ? trajectoryStep : frame) >= playbackFrames - 1} onClick={() => seekPlayback((activeTrajectory ? trajectoryStep : frame) + 1)} aria-label={t("viewer.timeline.next")} title={t("viewer.timeline.next")}><StepForward size={17} /></button>
          <span className="dense nowrap">{t("scene.frames.frame", { frame, last: cameras?.[cameraIndex]?.c2w.length ? cameras[cameraIndex].c2w.length - 1 : (poses?.T_object_world.length ?? 1) - 1 })}</span>
        </div>
      )}
    </div>
  );
}

/** Mode Render GPU: kiểm tra máy; đủ điều kiện thì bật viewer GPU và nhúng nó vào khung xem. */
function RenderCheckPanel({ runId, hasVideo }: { runId: string; hasVideo: boolean }) {
  const { t } = useI18n();
  const check = useApi<RenderCheck>(`/api/runs/${seg(runId)}/render-check`);
  const [viewer, setViewer] = useState<GpuViewerStatus | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  // Frame server (mode Kết hợp) cũng hiện trong cùng trạng thái; nó không phải viewer, nhúng
  // nó vào iframe chỉ ra JSON 409, nên chỉ coi là "của mình" khi đúng loại viewer.
  const mine = viewer && viewer.run_id === runId && viewer.kind !== "frames" ? viewer : null;

  // Hỏi trạng thái viewer: lần đầu, rồi mỗi giây khi đang khởi động.
  useEffect(() => {
    let alive = true;
    const poll = () => api<GpuViewerStatus>("/api/gpu-viewer").then((v) => alive && setViewer(v)).catch(() => undefined);
    void poll();
    if (mine?.state !== "starting") return () => void (alive = false);
    const timer = window.setInterval(poll, 1000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [mine?.state]);

  const start = async () => {
    setError(null);
    try {
      setViewer(await post<GpuViewerStatus>(`/api/runs/${seg(runId)}/gpu-viewer`, {}));
    } catch (err) {
      setError(asApiError(err));
    }
  };
  const stop = async () => {
    try {
      setViewer(await del<GpuViewerStatus>("/api/gpu-viewer"));
    } catch (err) {
      setError(asApiError(err));
    }
  };

  const viewerUrl = mine?.state === "running" ? viewerProxyUrl(mine) : null;
  if (mine?.state === "running" && viewerUrl) {
    return (
      <div className="gpu-frame">
        <iframe src={viewerUrl} title={t("viewer.mode.gpu")} />
        <div className="row gpu-stop" style={{ gap: 6 }}>
          {mine.port && (
            <InfoTip>
              {t("viewer.gpu.remote_hint", { port: mine.port })}
            </InfoTip>
          )}
          <button className="btn sm" onClick={() => void stop()}>
            <Power size={16} />
            {t("viewer.gpu.stop")}
          </button>
        </div>
      </div>
    );
  }
  return (
    <div className="box render-check">
      <strong>{t("viewer.gpu.title")}</strong>
      {check.error && <ErrorBox error={check.error} />}
      {!check.data && !check.error && <span className="small muted">{t("viewer.gpu.checking")}</span>}
      {check.data?.supported === false && <Note kind="info">{t("viewer.gpu.unsupported")}</Note>}
      {check.data && check.data.supported !== false && (
        <>
          <ul>
            {check.data.checks.map((item) => (
              <li key={item.id}>
                {item.ok ? <CheckCircle2 size={18} className="ok-ink" /> : <XCircle size={18} className="bad-ink" />}
                <span>
                  <b>{t(`viewer.gpu.check.${item.id}`)}</b>
                  <span className="small muted"> {item.ok ? item.value : t(`viewer.gpu.fix.${item.id}`)}</span>
                </span>
              </li>
            ))}
          </ul>
          <ErrorBox error={error} />
          {mine?.state === "starting" && <Note kind="info">{t("viewer.gpu.starting")}</Note>}
          {mine?.state === "exited" && (
            <>
              <Note kind="warn">{t("viewer.gpu.exited", { code: mine.exit_code ?? "?" })}</Note>
              {mine.log && <pre className="log small">{mine.log}</pre>}
            </>
          )}
          {check.data.ready ? (
            <div className="row" style={{ gap: 8 }}>
              <button className="btn primary" onClick={() => void start()} disabled={mine?.state === "starting"}>
                <Power size={17} />
                {t("viewer.gpu.start")}
              </button>
              {mine?.state === "starting" && (
                <button className="btn" onClick={() => void stop()}>
                  {t("viewer.gpu.stop")}
                </button>
              )}
            </div>
          ) : (
            <>
              <Note kind="warn">{t(hasVideo ? "viewer.gpu.not_ready" : "viewer.gpu.not_ready_no_video")}</Note>
              <div className="row wrap" style={{ gap: 8 }}>
                <button className="btn sm" onClick={check.reload}>
                  {t("viewer.gpu.recheck")}
                </button>
                <a className="btn sm ghost" href={href({ page: "run", runId })}>
                  {t("viewer.info.open_run")}
                </a>
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
}
