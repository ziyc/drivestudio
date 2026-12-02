// Thành phần giao diện dùng ở nhiều màn hình: panel, nhãn trạng thái, hộp lỗi, khung đang tải,
// trạng thái trống, tab, nút chọn, hộp thoại xác nhận, ngăn kéo bên phải, thông báo nổi, và icon
// giải thích (InfoTip) thay cho các câu giải thích dài nằm sẵn trên màn hình.
import { AlertTriangle, CheckCircle2, Info, X, XCircle } from "lucide-react";
import { EmptySign } from "./Illustration";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { asApiError, type ApiError } from "../api/client";
import { useI18n } from "../i18n";

export function Panel({
  title,
  sub,
  tools,
  children,
  flush,
  id,
  info,
}: {
  title?: ReactNode;
  info?: ReactNode;
  sub?: ReactNode;
  tools?: ReactNode;
  children: ReactNode;
  flush?: boolean;
  id?: string;
}) {
  return (
    <section className="panel" id={id}>
      {(title || tools) && (
        <header className="panel-head">
          {title && <h2>{title}</h2>}
          {info && <InfoTip>{info}</InfoTip>}
          {sub && <span className="sub">{sub}</span>}
          {tools && <div className="tools">{tools}</div>}
        </header>
      )}
      <div className={`panel-body${flush ? " flush" : ""}`}>{children}</div>
    </section>
  );
}

export function PageHead({ title, info, actions, meta }: { title: ReactNode; info?: ReactNode; actions?: ReactNode; meta?: ReactNode }) {
  return (
    <div className="page-head">
      <div className="titles">
        <div className="title-row">
          <h1>{title}</h1>
          {info && <InfoTip>{info}</InfoTip>}
        </div>
        {meta}
      </div>
      {actions && <div className="actions">{actions}</div>}
    </div>
  );
}

export function Status({ value }: { value: string }) {
  const { t } = useI18n();
  // Trạng thái lạ (ví dụ trạng thái mới của Kaggle) thì hiện nguyên giá trị, không hiện tên khoá i18n.
  const key = `common.status.${value}`;
  const text = t(key);
  return <span className={`status ${value}`}>{text === key ? value : text}</span>;
}

export function Skeleton({ height = 16, width = "100%" }: { height?: number; width?: number | string }) {
  return <div className="skeleton" style={{ height, width }} aria-hidden="true" />;
}

export function Loading({ rows = 3 }: { rows?: number }) {
  const { t } = useI18n();
  return (
    <div className="stack" style={{ gap: 12, padding: 6 }} role="status" aria-label={t("common.state.loading")}>
      {Array.from({ length: rows }, (_, i) => (
        <Skeleton key={i} height={18} width={`${90 - i * 12}%`} />
      ))}
    </div>
  );
}

export function Empty({ title, children, action }: { title: ReactNode; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="empty">
      <EmptySign />
      <h3>{title}</h3>
      {children}
      {action}
    </div>
  );
}

export type NoticeKind = "info" | "warn" | "error" | "success";

/** Khung thông báo / cảnh báo chuẩn trên toàn Studio: phân biệt rõ 4 mức độ (info, warn, error, success). */
export function Note({
  kind = "info",
  title,
  actions,
  className,
  role,
  children,
}: {
  kind?: NoticeKind;
  title?: ReactNode;
  actions?: ReactNode;
  className?: string;
  role?: "alert" | "status";
  children?: ReactNode;
}) {
  const icon =
    kind === "error" ? (
      <XCircle size={17} />
    ) : kind === "warn" ? (
      <AlertTriangle size={17} />
    ) : kind === "success" ? (
      <CheckCircle2 size={17} />
    ) : (
      <Info size={17} />
    );
  return (
    <div className={`alert ${kind}${className ? ` ${className}` : ""}`} role={role ?? (kind === "error" ? "alert" : "status")}>
      <span className="alert-icon" aria-hidden="true">
        {icon}
      </span>
      <div className="alert-body">
        {title && <div className="alert-title">{title}</div>}
        {children != null && <div className="alert-content">{children}</div>}
      </div>
      {actions && <div className="alert-actions">{actions}</div>}
    </div>
  );
}

/** Hộp lỗi API. Ở tiếng Anh, tiêu đề dịch theo error.code; thông báo gốc tiếng Việt vẫn hiện. */
export function ErrorBox({ error, onRetry }: { error: ApiError | null | undefined; onRetry?: () => void }) {
  const { t, locale } = useI18n();
  if (!error) return null;
  const reasons = (error.details?.reasons as { message: string }[] | undefined) ?? [];
  const hasBody = locale === "en" || reasons.length > 0;
  return (
    <Note
      kind="error"
      role="alert"
      title={locale === "en" ? t(`errors.${error.code}`) : error.message}
      actions={
        onRetry ? (
          <button type="button" className="btn sm" onClick={onRetry}>
            {t("workspace.retry")}
          </button>
        ) : undefined
      }
    >
      {hasBody ? (
        <>
          {locale === "en" && <div className="detail">{error.message}</div>}
          {reasons.length > 0 && (
            <ul>
              {reasons.map((reason) => (
                <li key={reason.message}>{reason.message}</li>
              ))}
            </ul>
          )}
        </>
      ) : null}
    </Note>
  );
}

export function Tabs<T extends string>({
  value,
  onChange,
  items,
}: {
  value: T;
  onChange: (value: T) => void;
  items: { value: T; label: ReactNode; badge?: ReactNode }[];
}) {
  return (
    <div className="tabs" role="tablist" onKeyDown={(event) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      const current = items.findIndex((item) => item.value === value);
      const index = event.key === "Home" ? 0 : event.key === "End" ? items.length - 1
        : (current + (event.key === "ArrowRight" ? 1 : -1) + items.length) % items.length;
      if (!items[index]) return;
      onChange(items[index].value);
      event.currentTarget.querySelectorAll<HTMLButtonElement>("[role=tab]")[index]?.focus();
    }}>
      {items.map((item) => (
        <button
          key={item.value}
          role="tab"
          type="button"
          tabIndex={item.value === value ? 0 : -1}
          aria-selected={item.value === value}
          onClick={() => onChange(item.value)}
        >
          {item.label}
          {item.badge !== undefined && item.badge !== null && <span className="badge">{item.badge}</span>}
        </button>
      ))}
    </div>
  );
}

export function Segmented<T extends string | number | boolean>({
  value,
  options,
  onChange,
  label,
  disabled,
}: {
  value: T | undefined;
  options: { value: T; label: ReactNode; title?: string; disabled?: boolean }[];
  onChange: (value: T) => void;
  label: string;
  disabled?: boolean;
}) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={String(option.value)}
          type="button"
          aria-pressed={option.value === value}
          disabled={disabled || option.disabled}
          title={option.title}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}

/** Giữ focus trong lớp phủ trên cùng và trả lại nút mở khi đóng. */
export function useDialogFocus() {
  const ref = useRef<HTMLDivElement>(null);
  // Ghi nhớ trước commit: autoFocus của con chạy trước useEffect.
  const previousRef = useRef(document.activeElement as HTMLElement | null);
  useEffect(() => {
    const previous = previousRef.current;
    const container = ref.current;
    if (!container) return;
    const elements = () => Array.from(container.querySelectorAll<HTMLElement>(
      'button:not(:disabled), a[href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex="0"]',
    )).filter((element) => element.getClientRects().length > 0);
    (container.querySelector<HTMLElement>("[data-initial-focus]") ?? elements()[0] ?? container).focus();
    const onKey = (event: KeyboardEvent) => {
      const dialogs = document.querySelectorAll('[aria-modal="true"]');
      if (!container.contains(dialogs[dialogs.length - 1]) && container !== dialogs[dialogs.length - 1]) return;
      if (event.key !== "Tab") return;
      const focusable = elements();
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (!first) { event.preventDefault(); container.focus(); return; }
      if (event.shiftKey && (document.activeElement === first || !container.contains(document.activeElement))) {
        event.preventDefault(); last.focus();
      } else if (!event.shiftKey && (document.activeElement === last || !container.contains(document.activeElement))) {
        event.preventDefault(); first.focus();
      }
    };
    document.addEventListener("keydown", onKey, true);
    return () => {
      document.removeEventListener("keydown", onKey, true);
      if (previous?.isConnected) previous.focus();
    };
  }, []);
  return ref;
}

/** Đóng lớp phủ trên cùng bằng Escape; tooltip đã xử lý phím thì không đóng tiếp. */
function useEscape(onClose: () => void, disabled = false, container?: { current: HTMLDivElement | null }) {
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || disabled) return;
      const dialogs = document.querySelectorAll('[aria-modal="true"]');
      const top = dialogs[dialogs.length - 1];
      if (container?.current && top && !container.current.contains(top)) return;
      // Tooltip xử lý Escape trên document trước listener của lớp phủ.
      event.preventDefault();
      event.stopImmediatePropagation();
      closeRef.current();
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [disabled]);
}

/** Hộp thoại xác nhận trước một việc khó hoàn tác (xoá). Liệt kê những gì sẽ bị ảnh hưởng. */
export function Confirm({
  title,
  body,
  items,
  confirmLabel,
  danger,
  onConfirm,
  onClose,
}: {
  title: ReactNode;
  body?: ReactNode;
  items?: string[];
  confirmLabel: string;
  danger?: boolean;
  onConfirm: () => Promise<void> | void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);
  const dialogRef = useDialogFocus();
  useEscape(onClose, busy, dialogRef);
  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      await onConfirm();
      onClose();
    } catch (err) {
      // Lỗi không phải của API (mất mạng, lỗi JS) không có mã: đổi sang ApiError để tiêu đề
      // không thành "errors.undefined".
      setError(asApiError(err));
      setBusy(false);
    }
  };
  return (
    <div ref={dialogRef} className="overlay" onMouseDown={(e) => e.target === e.currentTarget && !busy && onClose()}>
      <div className="dialog" role="alertdialog" aria-modal="true" aria-label={typeof title === "string" ? title : undefined}>
        <div className="dialog-body">
          <h2>{title}</h2>
          {body && <p className="muted">{body}</p>}
          {items && items.length > 0 && (
            <ul>
              {items.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          )}
          <ErrorBox error={error} />
        </div>
        <div className="dialog-foot">
          <button data-initial-focus={danger ? "" : undefined} className="btn" onClick={onClose} disabled={busy}>
            {t("common.action.cancel")}
          </button>
          <button data-initial-focus={!danger ? "" : undefined} className={`btn ${danger ? "danger solid" : "primary"}`} onClick={run} disabled={busy}>
            {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}

export function Drawer({
  title,
  info,
  onClose,
  children,
  foot,
}: {
  title: ReactNode;
  info?: ReactNode;
  onClose: () => void;
  children: ReactNode;
  foot?: ReactNode;
}) {
  const { t } = useI18n();
  const dialogRef = useDialogFocus();
  useEscape(onClose, false, dialogRef);
  const titleId = useId();
  return (
    <div ref={dialogRef} className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <aside className="drawer" role="dialog" aria-modal="true" aria-labelledby={titleId}>
        <header className="drawer-head">
          <h2 id={titleId}>{title}</h2>
          {info && <InfoTip>{info}</InfoTip>}
          <span className="grow" />
          <button className="btn ghost icon" onClick={onClose} aria-label={t("common.action.close")}>
            <X size={20} />
          </button>
        </header>
        <div className="drawer-body">{children}</div>
        {foot && <footer className="drawer-foot">{foot}</footer>}
      </aside>
    </div>
  );
}

// ------------------------------------------------------------------ icon giải thích

const TIP_WIDTH = 320;
const TIP_MARGIN = 16;

/**
 * Icon tròn chữ "i" kèm khung giải thích ngắn: hiện khi rê chuột, khi tab tới bằng bàn phím hoặc
 * khi chạm vào (màn hình cảm ứng); đóng khi chuột rời đi, bấm ra ngoài, cuộn trang hoặc nhấn Esc.
 * Khung đặt cố định theo màn hình nên không bị panel hay bảng cắt mất, và tự lật lên trên hoặc
 * sang trái khi gần mép. Icon là ``span`` có vai trò nút (không phải ``button``) để đặt được trong
 * ``<label>`` mà không làm nhãn trỏ nhầm sang nó.
 */
export function InfoTip({ children, label, warn }: { children: ReactNode; label?: string; warn?: boolean }) {
  const { t } = useI18n();
  const id = useId();
  const ref = useRef<HTMLSpanElement>(null);
  const [pos, setPos] = useState<{ left: number; top?: number; bottom?: number; width: number } | null>(null);

  const show = () => {
    const rect = ref.current?.getBoundingClientRect();
    if (!rect) return;
    const width = Math.min(TIP_WIDTH, window.innerWidth - 2 * TIP_MARGIN);
    const left = Math.min(Math.max(rect.left - 10, TIP_MARGIN), window.innerWidth - width - TIP_MARGIN);
    const below = rect.bottom + 180 < window.innerHeight;
    setPos(below ? { left, top: rect.bottom + 8, width } : { left, bottom: window.innerHeight - rect.top + 8, width });
  };
  const hide = () => setPos(null);

  useEffect(() => {
    if (!pos) return;
    const onDown = (event: Event) => {
      if (!ref.current?.contains(event.target as Node)) hide();
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); hide(); }
    };
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    window.addEventListener("scroll", hide, true);
    window.addEventListener("resize", hide);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
      window.removeEventListener("scroll", hide, true);
      window.removeEventListener("resize", hide);
    };
  }, [pos]);

  return (
    <span ref={ref} className={`infotip${warn ? " warn" : ""}`} onMouseEnter={show} onMouseLeave={hide}>
      <span
        role="button"
        tabIndex={0}
        className="infotip-btn"
        aria-label={label ?? t("common.info")}
        aria-expanded={pos != null}
        aria-describedby={pos ? id : undefined}
        onClick={(event) => {
          // Trong <label>: không để cú bấm chuyển sang ô nhập của nhãn.
          event.preventDefault();
          event.stopPropagation();
          show();
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            if (pos) hide();
            else show();
          }
        }}
        onFocus={(event) => event.currentTarget.matches(":focus-visible") && show()}
        onBlur={hide}
      >
        {warn ? <AlertTriangle size={15} aria-hidden="true" /> : <Info size={17} aria-hidden="true" />}
      </span>
      {pos && (
        <span role="tooltip" id={id} className="infotip-pop" style={pos}>
          {children}
        </span>
      )}
    </span>
  );
}

// ------------------------------------------------------------------ thông báo nổi

interface Toast {
  id: number;
  kind: "ok" | "bad" | "warn" | "info";
  title: string;
  detail?: string;
}

const ToastContext = createContext<(toast: Omit<Toast, "id">) => void>(() => undefined);

export function ToastProvider({ children }: { children: ReactNode }) {
  const { t } = useI18n();
  const [toasts, setToasts] = useState<Toast[]>([]);
  const dismiss = useCallback((id: number) => {
    setToasts((list) => list.filter((item) => item.id !== id));
  }, []);
  const push = useCallback((toast: Omit<Toast, "id">) => {
    const id = Date.now() + Math.random();
    setToasts((list) => [...list.slice(-3), { ...toast, id }]);
    const durationMs = toast.kind === "bad" ? 9000 : toast.kind === "warn" ? 6500 : 4500;
    window.setTimeout(() => setToasts((list) => list.filter((item) => item.id !== id)), durationMs);
  }, []);
  const iconOf = (kind: Toast["kind"]) =>
    kind === "ok" ? (
      <CheckCircle2 size={18} />
    ) : kind === "bad" ? (
      <XCircle size={18} />
    ) : kind === "warn" ? (
      <AlertTriangle size={18} />
    ) : (
      <Info size={18} />
    );
  return (
    <ToastContext.Provider value={push}>
      {children}
      <div className="toasts" aria-live="polite">
        {toasts.map((toast) => (
          <div key={toast.id} className={`toast ${toast.kind}`} role={toast.kind === "bad" ? "alert" : "status"}>
            <span className="toast-icon" aria-hidden="true">
              {iconOf(toast.kind)}
            </span>
            <div className="toast-body grow">
              <div className="toast-title">{toast.title}</div>
              {toast.detail && <div className="detail">{toast.detail}</div>}
            </div>
            <button
              type="button"
              className="btn ghost icon sm toast-close"
              onClick={() => dismiss(toast.id)}
              aria-label={t("workspace.close")}
              title={t("workspace.close")}
            >
              <X size={14} />
            </button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast() {
  return useContext(ToastContext);
}

// ------------------------------------------------------------------ định dạng

export function yesNo(value: boolean | null | undefined, t: (key: string) => string): string {
  if (value === null || value === undefined) return t("common.field.unknown");
  return t(value ? "common.field.yes" : "common.field.no");
}

/** Số nguyên lớn viết gọn: 1 250 000 → "1.25M", 30 000 → "30k". */
export function count(value: number | null | undefined): string {
  if (value == null) return "–";
  if (value >= 1e6) return `${(value / 1e6).toFixed(2)}M`;
  if (value >= 1e4) return `${Math.round(value / 1e3)}k`;
  return String(value);
}

export function fixed(value: number | null | undefined, digits = 2): string {
  return value === null || value === undefined ? "–" : value.toFixed(digits);
}

export function optionsText(options: Record<string, unknown>): string {
  return Object.entries(options)
    .map(([name, value]) => `${name}=${String(value)}`)
    .join(", ");
}

export function bytes(size: number): string {
  if (size < 1024) return `${size} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = size / 1024;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(value < 10 ? 1 : 0)} ${units[unit]}`;
}

/**
 * Khoảng thời gian dễ đọc theo ngôn ngữ giao diện (thuộc tính ``lang`` của trang, do I18nProvider
 * đặt): "45 giây", "24 phút", "2 giờ 45 phút"; tiếng Anh "45 s", "24 min", "2 h 45 min". Phút làm
 * tròn tới số nguyên.
 */
export function duration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return "–";
  const en = document.documentElement.lang.startsWith("en");
  const [sec, min, hour] = en ? ["s", "min", "h"] : ["giây", "phút", "giờ"];
  if (seconds < 59.5) return `${Math.round(seconds)} ${sec}`;
  // Làm tròn ra phút trước rồi mới tách giờ, để không ra "1 giờ 60 phút".
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} ${min}`;
  const rest = minutes % 60;
  return rest ? `${Math.floor(minutes / 60)} ${hour} ${rest} ${min}` : `${Math.floor(minutes / 60)} ${hour}`;
}

/** Thời gian đã qua kể từ một mốc, dạng ngắn theo ngôn ngữ đang dùng. */
/**
 * Thời điểm dễ đọc: trong vòng 24 giờ ghi tương đối ("5 phút trước", "3 giờ trước"); xa hơn ghi ngày
 * tháng năm và giờ cụ thể ("16/11/2026 14:05"), vì "hôm qua", "3 ngày trước" phải tự nhẩm ra ngày
 * và lệch dần khi trang để mở lâu.
 */
export function ago(date: string | number | null | undefined, locale: string): string {
  if (date === null || date === undefined) return "–";
  const ms = typeof date === "number" ? date * 1000 : Date.parse(date);
  if (Number.isNaN(ms)) return "–";
  const seconds = (ms - Date.now()) / 1000;
  if (Math.abs(seconds) >= 86400) {
    // Ghép ngày rồi giờ: định dạng gộp của tiếng Việt đặt giờ trước ("12:32 14/11/2026").
    const day = new Intl.DateTimeFormat(locale, { day: "2-digit", month: "2-digit", year: "numeric" }).format(ms);
    const time = new Intl.DateTimeFormat(locale, { hour: "2-digit", minute: "2-digit", hour12: false }).format(ms);
    return `${day} ${time}`;
  }
  const format = new Intl.RelativeTimeFormat(locale, { numeric: "auto" });
  const steps: [number, Intl.RelativeTimeFormatUnit][] = [
    [60, "second"],
    [3600, "minute"],
    [86400, "hour"],
  ];
  const divisors = [1, 60, 3600];
  const index = steps.findIndex(([limit]) => Math.abs(seconds) < limit);
  return format.format(Math.round(seconds / divisors[index]), steps[index][1]);
}

/** Bảng màu Turbo (Google), xấp xỉ đa thức; t trong [0, 1]. Dùng tô ô metric. */
export function turbo(t: number): string {
  const x = Math.min(1, Math.max(0, t));
  const r = 34.61 + x * (1172.33 - x * (10793.56 - x * (33300.12 - x * (38394.49 - x * 14825.05))));
  const g = 23.31 + x * (557.33 + x * (1225.33 - x * (3574.96 - x * (1073.77 + x * 707.56))));
  const b = 27.2 + x * (3211.1 - x * (15327.97 - x * (27814 - x * (22569.18 - x * 6838.66))));
  const clamp = (v: number) => Math.round(Math.min(255, Math.max(0, v)));
  return `rgb(${clamp(r)}, ${clamp(g)}, ${clamp(b)})`;
}
