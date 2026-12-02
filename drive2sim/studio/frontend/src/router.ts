// Điều hướng bằng hash URL (#/scenes/<id>, #/runs/<id>...), không cần thư viện router: FastAPI
// phục vụ một file index.html duy nhất, và hash giữ được trang khi tải lại.
import { useEffect, useState } from "react";

export type Route =
  | { page: "overview" }
  | { page: "scenes" }
  | { page: "scene"; sceneId: string }
  | {
      page: "new";
      sceneId?: string;
      splitId?: string;
      // điền sẵn từ đề xuất của Trợ lý
      approachId?: string;
      preset?: string;
      executor?: "local" | "kaggle" | "colab";
      quick?: boolean;
    }
  | { page: "runs"; sceneId?: string; status?: string }
  | { page: "run"; runId: string }
  // runIds: chỉ hiện các run này (link "Xem trên trang So sánh" của một nhóm benchmark)
  | { page: "compare"; sceneId?: string; splitId?: string; runIds?: string[] }
  | { page: "benchmark"; name?: string }
  | { page: "viewer"; runId?: string }
  | { page: "drive"; runId?: string }
  | { page: "storage"; focus?: string }
  | { page: "libraries" };

export type Page = Route["page"];

function safeDecode(part: string): string {
  try {
    return decodeURIComponent(part);
  } catch {
    return part;
  }
}

export function parseRoute(hash: string): Route {
  const [path, query = ""] = hash.replace(/^#/, "").split("?");
  const params = new URLSearchParams(query);
  const get = (name: string) => params.get(name) ?? undefined;
  const parts = path.split("/").filter(Boolean).map(safeDecode);
  switch (parts[0]) {
    case "scenes":
      return parts[1] ? { page: "scene", sceneId: parts[1] } : { page: "scenes" };
    case "new":
      return {
        page: "new",
        sceneId: get("scene"),
        splitId: get("split"),
        approachId: get("approach"),
        preset: get("preset"),
        executor: (["local", "kaggle", "colab"] as const).find((e) => e === get("executor")),
        quick: get("quick") === "1" || undefined,
      };
    case "runs":
      return parts[1] ? { page: "run", runId: parts[1] } : { page: "runs", sceneId: get("scene"), status: get("status") };
    case "compare":
      return { page: "compare", sceneId: get("scene"), splitId: get("split"), runIds: get("runs")?.split(",").filter(Boolean) };
    case "benchmark":
      return { page: "benchmark", name: parts[1] };
    case "viewer":
      return { page: "viewer", runId: get("run") };
    case "drive":
      return { page: "drive", runId: get("run") };
    case "storage":
      return { page: "storage", focus: get("focus") };
    case "libraries":
      return { page: "libraries" };
    default:
      return { page: "overview" };
  }
}

function withQuery(path: string, values: Record<string, string | undefined>): string {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(values)) if (value) params.set(key, value);
  const query = params.toString();
  return `#/${path}${query ? `?${query}` : ""}`;
}

export function href(route: Route): string {
  const enc = encodeURIComponent;
  switch (route.page) {
    case "scenes":
      return "#/scenes";
    case "scene":
      return `#/scenes/${enc(route.sceneId)}`;
    case "new":
      return withQuery("new", {
        scene: route.sceneId,
        split: route.splitId,
        approach: route.approachId,
        preset: route.preset,
        executor: route.executor,
        quick: route.quick ? "1" : undefined,
      });
    case "runs":
      return withQuery("runs", { scene: route.sceneId, status: route.status });
    case "run":
      return `#/runs/${enc(route.runId)}`;
    case "compare":
      return withQuery("compare", { scene: route.sceneId, split: route.splitId, runs: route.runIds?.length ? route.runIds.join(",") : undefined });
    case "benchmark":
      return route.name ? `#/benchmark/${enc(route.name)}` : "#/benchmark";
    case "viewer":
      return withQuery("viewer", { run: route.runId });
    case "drive":
      return withQuery("drive", { run: route.runId });
    case "storage":
      return withQuery("storage", { focus: route.focus });
    case "libraries":
      return "#/libraries";
    default:
      return "#/";
  }
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parseRoute(window.location.hash));
  useEffect(() => {
    const onChange = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

export function go(route: Route): void {
  window.location.hash = href(route);
}

/** Giữ tab của trang chi tiết trong URL để reload, Back và link chia sẻ không mất ngữ cảnh. */
export function usePageTab<T extends string>(
  values: readonly T[],
  fallback: T,
): [T, (value: T, opts?: { replace?: boolean }) => void] {
  useRoute();
  const [path, query = ""] = window.location.hash.split("?");
  const params = new URLSearchParams(query);
  const candidate = params.get("tab");
  const value = values.find((item) => item === candidate) ?? fallback;
  const choose = (next: T, opts?: { replace?: boolean }) => {
    const nextParams = new URLSearchParams(window.location.hash.split("?")[1] ?? "");
    if (next === fallback) nextParams.delete("tab");
    else nextParams.set("tab", next);
    const nextQuery = nextParams.toString();
    const nextHash = path + (nextQuery ? `?${nextQuery}` : "");
    if (opts?.replace) {
      window.history.replaceState(null, "", `${window.location.pathname}${window.location.search}${nextHash}`);
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    } else {
      window.location.hash = nextHash;
    }
  };
  return [value, choose];
}
