// Khung trang: thanh điều hướng bên trái, rộng vừa nội dung (thu gọn còn icon bằng nút cạnh logo hoặc
// Ctrl+B, nhớ trong trình duyệt), thanh trên có đường dẫn trang, nút hoạt động (run đang
// chạy và việc nền), ô tìm nhanh (Ctrl+K), nút đổi giao diện sáng/tối và ngôn ngữ.
import {
  AlertTriangle,
  Bot,
  Box,
  Boxes,
  Gamepad2,
  Gauge,
  HardDrive,
  Package,
  Languages,
  LayoutDashboard,
  ListChecks,
  ListOrdered,
  Monitor,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  Search,
  Sun,
  Trophy,
} from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useApi } from "../api/client";
import type { List } from "../api/types";
import { useI18n } from "../i18n";
import { useLive } from "../live";
import { href, type Page, type Route } from "../router";
import { runStatus, type RunItem } from "../runStatus";
import { ActivityDrawer } from "./ActivityDrawer";
import { AssistantDrawer } from "./AssistantDrawer";
import { InfoTip } from "./ui";
import { CommandPalette } from "./CommandPalette";

interface MenuItem {
  key: string;
  route: Route;
  pages: Page[];
  icon: ReactNode;
}

const ICON = 17;
const MENU: { group: string; items: MenuItem[] }[] = [
  { group: "workspace.navigation", items: [
    { key: "nav.menu.overview", route: { page: "overview" }, pages: ["overview"], icon: <LayoutDashboard size={ICON} /> },
    { key: "nav.menu.scenes", route: { page: "scenes" }, pages: ["scenes", "scene"], icon: <Boxes size={ICON} /> },
    { key: "nav.menu.runs", route: { page: "runs" }, pages: ["runs", "run", "new"], icon: <ListChecks size={ICON} /> },
  ] },
  { group: "workspace.analysis", items: [
    { key: "nav.menu.compare", route: { page: "compare" }, pages: ["compare"], icon: <Trophy size={ICON} /> },
    { key: "nav.menu.benchmark", route: { page: "benchmark" }, pages: ["benchmark"], icon: <ListOrdered size={ICON} /> },
  ] },
  { group: "workspace.spatial", items: [
    { key: "nav.menu.viewer", route: { page: "viewer" }, pages: ["viewer"], icon: <Box size={ICON} /> },
    { key: "nav.menu.drive", route: { page: "drive" }, pages: ["drive"], icon: <Gamepad2 size={ICON} /> },
  ] },
  { group: "workspace.system", items: [
    { key: "nav.menu.storage", route: { page: "storage" }, pages: ["storage"], icon: <HardDrive size={ICON} /> },
    { key: "nav.menu.libraries", route: { page: "libraries" }, pages: ["libraries"], icon: <Package size={ICON} /> },
  ] },
];

type Theme = "system" | "light" | "dark";
const THEME_KEY = "d2s.theme";

function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(() => {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      return saved === "dark" || saved === "light" || saved === "system" ? saved : "system";
    } catch {
      return "system";
    }
  });
  useEffect(() => {
    if (theme === "system") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      // trình duyệt chặn lưu: vẫn đổi trong phiên này
    }
  }, [theme]);
  const next = () => setTheme((t) => (t === "system" ? "dark" : t === "dark" ? "light" : "system"));
  return [theme, next];
}

function Crumbs({ route }: { route: Route }) {
  const { t } = useI18n();
  const parent = (page: Page, label: string) => (
    <>
      <a href={href({ page } as Route)}>{label}</a>
      <span aria-hidden="true">/</span>
    </>
  );
  return (
    <nav className="crumbs" aria-label={t("nav.crumbs")}>
      {route.page === "scene" && (
        <>
          {parent("scenes", t("nav.menu.scenes"))}
          <span className="here ellipsis">{route.sceneId}</span>
        </>
      )}
      {route.page === "run" && (
        <>
          {parent("runs", t("nav.menu.runs"))}
          <span className="here ellipsis">{route.runId}</span>
        </>
      )}
      {route.page !== "scene" && route.page !== "run" && <span className="here">{t(`nav.menu.${route.page === "new" ? "new_run" : route.page}`)}</span>}
    </nav>
  );
}

const NAV_KEY = "d2s.nav.collapsed";
function readFlag(key: string): boolean {
  try {
    return localStorage.getItem(key) === "1";
  } catch {
    return false;
  }
}
function writeFlag(key: string, value: boolean): void {
  try {
    localStorage.setItem(key, value ? "1" : "0");
  } catch {
    // Không lưu được (chế độ riêng tư): chỉ mất việc nhớ trạng thái.
  }
}

export function Layout({ route, children }: { route: Route; children: ReactNode }) {
  const { t, locale, setLocale } = useI18n();
  const live = useLive();
  const [theme, nextTheme] = useTheme();
  const [palette, setPalette] = useState(false);
  // Thu gọn thanh điều hướng còn icon, để trang (bảng so sánh, Xem 3D) rộng hơn.
  const [collapsed, setCollapsed] = useState<boolean>(() => readFlag(NAV_KEY));
  const toggleNav = () =>
    setCollapsed((value) => {
      writeFlag(NAV_KEY, !value);
      return !value;
    });
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "b") {
        event.preventDefault();
        toggleNav();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  const [activity, setActivity] = useState(false);
  const [assistant, setAssistant] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const triggerRefresh = () => {
    live.refreshAll();
    setRefreshing(true);
    window.setTimeout(() => setRefreshing(false), 600);
  };
  // "Đang chạy" = đang chạy + đang chờ, cùng cách đếm với trang Tổng quan và ngăn Hoạt động.
  const running = useApi<List<RunItem>>(`/api/runs?status=running&_=${live.tick}`);
  const pending = useApi<List<RunItem>>(`/api/runs?status=pending&_=${live.tick}`);
  const studio = useApi<{ workdir: string; demo: boolean }>("/api/studio");
  // Chỉ đếm run thật sự đang chạy hoặc chờ máy; run Kaggle đã xong mà chưa tải về, hay chưa đẩy
  // lên, không tính (runStatus.ts).
  const runningCount = [...(running.data?.items ?? []), ...(pending.data?.items ?? [])].filter((r) =>
    ["running", "pending"].includes(runStatus(r, live.statuses[r.run_id])),
  ).length;
  const activeJobs = live.jobs.filter((job) => job.status === "queued" || job.status === "running").length;
  const busy = runningCount + activeJobs;

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setPalette((open) => !open);
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, []);

  const mainRef = useRef<HTMLElement>(null);
  const pageKey =
    route.page === "scene"
      ? `scene:${route.sceneId}`
      : route.page === "run"
        ? `run:${route.runId}`
        : route.page === "benchmark"
          ? `benchmark:${route.name ?? ""}`
          : route.page;
  useEffect(() => {
    if (mainRef.current) mainRef.current.scrollTop = 0;
  }, [pageKey]);

  useEffect(() => {
    document.title = `${t(`nav.menu.${route.page === "new" ? "new_run" : route.page === "scene" ? "scenes" : route.page === "run" ? "runs" : route.page}`)} · drive2sim Studio`;
  }, [route, locale]);

  const ThemeIcon = theme === "dark" ? Moon : theme === "light" ? Sun : Monitor;
  return (
    <div className={`shell${collapsed ? " nav-collapsed" : ""}`}>
      <a className="skip-link" href="#main-content" onClick={(event) => { event.preventDefault(); document.getElementById("main-content")?.focus(); }}>{t("workspace.skip")}</a>
      <nav className="nav" aria-label="drive2sim">
        <div className="brand-row">
          <a className="brand" href="#/">
            <span className="brand-mark" aria-hidden="true">
              <Gauge size={20} />
            </span>
            <span className="brand-name">
              drive<b>2</b>sim
            </span>
          </a>
          <button
            className="btn ghost icon nav-toggle"
            onClick={toggleNav}
            title={t(collapsed ? "nav.expand" : "nav.collapse")}
            aria-label={t(collapsed ? "nav.expand" : "nav.collapse")}
            aria-expanded={!collapsed}
          >
            {collapsed ? <PanelLeftOpen size={20} /> : <PanelLeftClose size={20} />}
          </button>
        </div>
        {MENU.map((section) => (
          <div key={section.group} className={`nav-section${section.group === "workspace.system" ? " nav-system" : ""}`}>
            {section.group && <div className="nav-group">{t(section.group)}</div>}
            {section.items.map((item) => (
              <a key={item.key} href={href(item.route)} aria-current={item.pages.includes(route.page) ? "page" : undefined} title={t(item.key)} aria-label={t(item.key)}>
                {item.icon}
                <span className="label-long">{t(item.key)}</span>
                {item.key === "nav.menu.runs" && runningCount > 0 && <span className="count">{runningCount}</span>}
              </a>
            ))}
          </div>
        ))}
        <div className="workspace-connection" role="status">
          <span className={`connection-dot ${live.connection}`} />
          <span>{t(`workspace.connection.${live.connection}`)}</span>
        </div>
      </nav>
      <div className="main">
        <header className="topbar">
          <Crumbs route={route} />
          {studio.data?.demo && (
            <span className="demo-badge" aria-label={t("nav.demo.label")}>
              <span className="demo-label">{t("nav.demo.label")}</span><span className="demo-short">{t("workspace.demo.short")}</span>
              <InfoTip>{t("nav.demo.info", { workdir: studio.data.workdir })}</InfoTip>
            </span>
          )}
          <button className="search-button" onClick={() => setPalette(true)}>
            <Search size={19} />
            <span className="label">{t("nav.search.button")}</span>
            <kbd>Ctrl K</kbd>
          </button>
          <button className={`activity${busy ? " busy" : ""}`} onClick={() => setActivity(true)} aria-label={t("nav.activity.title")}>
            <span className="pulse" />
            {busy ? t("nav.activity.busy", { count: busy }) : t("nav.activity.idle")}
          </button>
          <button
            className="btn ghost icon"
            onClick={triggerRefresh}
            title={
              live.lastUpdated
                ? t("nav.refresh.title_at", { time: new Date(live.lastUpdated).toLocaleTimeString() })
                : t("nav.refresh.title")
            }
            aria-label={t("nav.refresh.title")}
          >
            <RefreshCw size={18} className={refreshing ? "spin" : undefined} />
          </button>
          <button className="btn ghost sm" onClick={() => setAssistant(true)} title={t("assistant.title")}>
            <Bot size={19} />
            <span className="label">{t("assistant.button")}</span>
          </button>
          <button className="btn ghost icon" onClick={nextTheme} title={t(`nav.theme.${theme}`)} aria-label={t(`nav.theme.${theme}`)}>
            <ThemeIcon size={20} />
          </button>
          <button
            onClick={() => setLocale(locale === "vi" ? "en" : "vi")}
            className="btn ghost sm locale-toggle"
            title={t("nav.menu.language")}
          >
            <Languages size={19} />
            {locale === "vi" ? "VI" : "EN"}
          </button>
        </header>
        {(live.connection === "reconnecting" || live.jobsError) && (
          <div className="connection-banner" role="status">
            <AlertTriangle size={14} aria-hidden="true" />
            <span>{t(live.connection === "reconnecting" ? "workspace.connection.warning" : "workspace.jobs.warning")}</span>
            <button className="btn ghost sm" onClick={live.refreshJobs}>{t("workspace.retry")}</button>
          </div>
        )}
        <main ref={mainRef} className={`content page-${route.page}`} id="main-content" tabIndex={-1}>{children}</main>
      </div>
      {palette && <CommandPalette onClose={() => setPalette(false)} />}
      {activity && <ActivityDrawer onClose={() => setActivity(false)} />}
      {assistant && <AssistantDrawer page={route.page} onClose={() => setAssistant(false)} />}
    </div>
  );
}
