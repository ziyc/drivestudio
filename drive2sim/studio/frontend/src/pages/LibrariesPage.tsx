// Thư viện: những gì Studio cần trên máy này (môi trường chính, Instant NuRec, renderer CUDA, SDK
// dataset, công cụ), trạng thái từng mục và nút cài (GET /api/libraries, CONTRACTS mục 11.1), như
// bảng thư viện của Fisheye Fusion Lab. Mỗi lúc một việc cài; tiến độ, log, nút dừng ở đầu trang.
// "Cài tất cả" (POST /api/libraries/install-all) cài lần lượt mọi mục còn thiếu, trừ mục bulk=false.
import { CheckCircle2, CircleDashed, Clock3, Download, ExternalLink, HardDrive, PackageCheck, RefreshCw, Square, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import { ApiError, api, asApiError, post, seg } from "../api/client";
import { clock } from "../components/JobProgress";
import { Confirm, ErrorBox, Loading, PageHead, Panel } from "../components/ui";
import { useI18n } from "../i18n";
import { useLive } from "../live";

interface QueueItem {
  id: string;
  name: string;
  result: "waiting" | "running" | "installed" | "present" | "skipped" | "failed" | "cancelled";
  reason: string | null;
}

interface Install {
  state: "idle" | "running" | "succeeded" | "failed" | "cancelled";
  all: { state: "running" | "succeeded" | "failed" | "cancelled"; current: string | null; items: QueueItem[] } | null;
  env: string | null;
  step: number | null;
  steps: number | null;
  label: string | null;
  started_at: number | null;
  log: string;
  log_path: string | null;
}

interface Item {
  id: string;
  group: string;
  name: string;
  desc: string;
  links: [string, string][];
  size: string;
  minutes: number;
  requires: string[];
  installable: boolean;
  bulk: boolean;
  bulk_note?: string;
  status: "ok" | "partial" | "missing";
  found: string | null;
}

interface Catalog {
  groups: string[];
  items: Item[];
  install: Install;
}

function StatusIcon({ status }: { status: Item["status"] }) {
  if (status === "ok") return <CheckCircle2 size={17} className="ok-ink" />;
  if (status === "partial") return <CircleDashed size={17} />;
  return <XCircle size={17} className="bad-ink" />;
}

export function LibrariesPage() {
  const { t } = useI18n();
  const live = useLive();
  const [pendingInstall, setPendingInstall] = useState<Item | "all" | null>(null);
  const [groupFilter, setGroupFilter] = useState<string | null>(null);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [install, setInstall] = useState<Install | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [now, setNow] = useState(() => Date.now() / 1000);
  const installState = install?.all?.state ?? install?.state;
  const running = installState === "running";
  const installName = install?.all
    ? install.all.items.length === 1 ? install.all.items[0].name : t("libraries.all.name")
    : install?.env ?? "";

  const [refreshing, setRefreshing] = useState(false);

  const load = (refresh = false) => {
    setRefreshing(true);
    return api<Catalog>(`/api/libraries${refresh ? "?refresh=true" : ""}`)
      .then((result) => {
        setError(null);
        setCatalog(result);
        setInstall(result.install);
      })
      .catch((err) => setError(asApiError(err)))
      .finally(() => setRefreshing(false));
  };

  useEffect(() => {
    void load(true);
  }, [live.manualRefresh]);
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => {
      setNow(Date.now() / 1000);
      api<Install>("/api/environment/install")
        .then((result) => {
          setInstall(result);
          if (result.state !== "running" && result.all?.state !== "running") void load(true);
        })
        .catch((err) => setError(asApiError(err)));
    }, 3000);
    return () => window.clearInterval(timer);
  }, [running]);

  const start = async (item: Item) => {
    setError(null);
    try {
      setInstall(await post<Install>(`/api/libraries/${seg(item.id)}/install`));
    } catch (err) {
      setError(asApiError(err));
    }
  };
  const startAll = async () => {
    setError(null);
    try {
      setInstall(await post<Install>("/api/libraries/install-all"));
    } catch (err) {
      setError(asApiError(err));
    }
  };
  const cancel = async () => {
    try {
      setInstall(await post<Install>("/api/environment/install/cancel"));
    } catch (err) {
      setError(asApiError(err));
    }
  };

  if (!catalog) {
    return (
      <div className="page page-libraries">
        <PageHead title={t("libraries.page.title")} info={t("libraries.page.lede")} />
        {error ? <ErrorBox error={error} onRetry={() => void load(true)} /> : <Loading />}
      </div>
    );
  }
  const names = Object.fromEntries(catalog.items.map((item) => [item.id, item]));
  const ready = catalog.items.filter((item) => item.status === "ok").length;
  const needsAttention = catalog.items.length - ready;
  return (
    <div className="page page-libraries">
      <PageHead
        title={t("libraries.page.title")}
        info={t("libraries.page.lede")}
        actions={
          <>
            <button className="btn ghost" type="button" onClick={() => void load(true)} disabled={refreshing || running} title={t("libraries.action.rescan")}>
              <RefreshCw size={17} className={refreshing ? "spin" : undefined} />
              {t(refreshing ? "libraries.action.scanning" : "libraries.action.rescan")}
            </button>
            <button className="btn primary" type="button" onClick={() => setPendingInstall("all")} disabled={running || refreshing || !catalog.items.some((item) => item.bulk && item.status !== "ok")} title={t("libraries.all.help")}>
              <PackageCheck size={17} />
              {t("libraries.all.button")}
            </button>
          </>
        }
      />
      {install && installState !== "idle" && (
        <section className="library-install-status" aria-live="polite">
          <div className="row" style={{ gap: 8, alignItems: "center" }}>
            <b className="grow">
              {t(`libraries.install.${installState}`, { name: names[installName]?.name ?? installName })}
              {install.step ? ` · ${t("env.install.step", { step: install.step, steps: install.steps ?? "?", label: install.label ?? "" })}` : ""}
            </b>
            {running && install.started_at && <span className="small muted">{clock(now - install.started_at)}</span>}
            {running && (
              <button className="btn sm" type="button" onClick={() => void cancel()}>
                <Square size={14} />
                {t("env.install.cancel")}
              </button>
            )}
          </div>
          {running && (
            <div className={install.steps ? "progress" : "progress indeterminate"}>
              <i style={install.steps ? { width: `${(100 * Math.max(0, (install.step ?? 1) - 1)) / install.steps}%` } : undefined} />
            </div>
          )}
          {install.all && (
            <ul className="small stack" style={{ gap: 2, margin: 0, paddingLeft: 18 }}>
              {install.all.items.map((item) => (
                <li key={item.id} className={item.result === "failed" ? "bad-ink" : item.result === "running" ? "" : "muted"}>
                  {item.name}: {t(`libraries.all.result.${item.result}`)}
                  {item.reason ? ` (${item.reason})` : ""}
                </li>
              ))}
            </ul>
          )}
          {install.log && (
            <details open={installState === "failed"}>
              <summary className="small" style={{ cursor: "pointer" }}>
                {t("env.install.log", { path: install.log_path ?? "" })}
              </summary>
              <pre className="small" style={{ maxHeight: 220, overflow: "auto", whiteSpace: "pre-wrap" }}>
                {install.log.split("\n").slice(-60).join("\n")}
              </pre>
            </details>
          )}
        </section>
      )}
      <ErrorBox error={error} />
      <div className="library-overview">
        <p>{t("libraries.overview", { ready, total: catalog.items.length })}</p>
        {needsAttention > 0 && <span>{t("libraries.attention", { count: needsAttention })}</span>}
      </div>
      <div className="settings-layout">
        <nav className="settings-nav" aria-label={t("libraries.page.title")}>
          <button aria-pressed={groupFilter === null} onClick={() => setGroupFilter(null)}>
            <span>{t("workspace.settings.all")}</span>
            <span className="library-nav-count">{catalog.items.length}</span>
          </button>
          {catalog.groups.map((group) => (
            <button key={group} aria-pressed={groupFilter === group} onClick={() => setGroupFilter(group)}>
              <span>{group}</span>
              <span className="library-nav-count">{catalog.items.filter((item) => item.group === group).length}</span>
            </button>
          ))}
        </nav>
        <div className="settings-content stack">
          <p className="library-scope-note">{t("libraries.verification.hint")}</p>
          {catalog.groups.filter((group) => groupFilter === null || group === groupFilter).map((group) => (
            <Panel key={group} title={group} flush>
              <div className="library-list">
                {catalog.items.filter((item) => item.group === group).map((item) => {
                  const blocked = item.requires.filter((id) => names[id]?.status !== "ok");
                  const blockedMessage = t("libraries.requires", { names: blocked.map((id) => names[id]?.name ?? id).join(", ") });
                  return (
                    <article key={item.id} className="library-item" aria-labelledby={`library-${item.id}`}>
                      <div className="library-item-content">
                        <div className="library-item-heading">
                          <h3 id={`library-${item.id}`}>{item.name}</h3>
                          <span className={`library-status library-status-${item.status}`}>
                            <StatusIcon status={item.status} />
                            {t(`libraries.status.${item.status}`)}
                          </span>
                        </div>
                        <p className="library-description">{item.desc}</p>
                        {blocked.length > 0 && item.status !== "ok" && (
                          <p className="library-dependency">{blockedMessage}</p>
                        )}
                        <div className="library-links">
                          {item.links.map(([label, url]) => (
                            <a key={url} href={url} target="_blank" rel="noreferrer">
                              {label}<ExternalLink size={12} aria-hidden="true" />
                            </a>
                          ))}
                        </div>
                        {item.found && (
                          <details className="library-check-details">
                            <summary>{t("libraries.check.details")}</summary>
                            <p>{item.found}</p>
                          </details>
                        )}
                      </div>
                      <aside className="library-item-actions" aria-label={t("libraries.item.setup", { name: item.name })}>
                        <div className="library-estimates">
                          <span><HardDrive size={14} aria-hidden="true" />{item.size}</span>
                          {item.minutes > 0 && <span><Clock3 size={14} aria-hidden="true" />~{item.minutes} {t("libraries.minutes")}</span>}
                        </div>
                        {item.status !== "ok" && item.installable && (
                          <button className="btn sm primary" type="button"
                            onClick={() => setPendingInstall(item)}
                            disabled={running || refreshing || blocked.length > 0}
                            aria-label={t("libraries.item.install", { name: item.name })}
                            title={blocked.length ? blockedMessage : undefined}>
                            <Download size={14} aria-hidden="true" />{t("libraries.install")}
                          </button>
                        )}
                        {item.status !== "ok" && !item.installable && <span className="library-install-note">{t("libraries.manual")}</span>}
                        {item.installable && !item.bulk && <span className="library-install-note" title={item.bulk_note}>{item.bulk_note || t("libraries.all.excluded")}</span>}
                      </aside>
                    </article>
                  );
                })}
              </div>
            </Panel>
          ))}
        </div>
      </div>
      {pendingInstall && <Confirm
        title={pendingInstall === "all" ? t("libraries.all.button") : pendingInstall.name}
        body={pendingInstall === "all"
          ? t("libraries.all.confirm", { count: catalog.items.filter((item) => item.bulk && item.status !== "ok").length, names: catalog.items.filter((item) => item.bulk && item.status !== "ok").map((item) => item.name).join(", ") })
          : t("libraries.confirm", { name: pendingInstall.name, size: pendingInstall.size, minutes: pendingInstall.minutes })}
        confirmLabel={t("libraries.install")}
        onClose={() => setPendingInstall(null)}
        onConfirm={() => pendingInstall === "all" ? startAll() : start(pendingInstall)}
      />}
    </div>
  );
}
