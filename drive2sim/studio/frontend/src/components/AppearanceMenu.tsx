// Chọn bộ giao diện độc lập với chế độ sáng/tối; giữ lựa chọn cũ d2s.theme.
import { Monitor, Moon, Sun } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";
import { useI18n } from "../i18n";

type Design = "classic" | "workspace";
type Mode = "system" | "light" | "dark";
const DESIGN_KEY = "d2s.appearance";
const MODE_KEY = "d2s.theme";

function readChoice<T extends string>(key: string, choices: readonly T[], fallback: T): T {
  try {
    const saved = localStorage.getItem(key);
    return choices.find((choice) => choice === saved) ?? fallback;
  } catch {
    return fallback;
  }
}

function readDesign(): Design {
  return readChoice(DESIGN_KEY, ["classic", "workspace"], "classic");
}

function readMode(): Mode {
  return readChoice(MODE_KEY, ["system", "light", "dark"], "system");
}

function applyAppearance(design: Design, mode: Mode): void {
  document.documentElement.dataset.appearance = design;
  if (mode === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = mode;
}

/** Áp dụng lựa chọn trước khi React mount để tránh nháy sang bộ giao diện mặc định. */
export function initializeAppearance(): void {
  applyAppearance(readDesign(), readMode());
}

export function AppearanceMenu() {
  const { t } = useI18n();
  const [design, setDesign] = useState<Design>(readDesign);
  const [mode, setMode] = useState<Mode>(readMode);
  const [open, setOpen] = useState(false);
  const container = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const id = useId();
  const ModeIcon = mode === "dark" ? Moon : mode === "light" ? Sun : Monitor;

  useEffect(() => {
    applyAppearance(design, mode);
    try {
      localStorage.setItem(DESIGN_KEY, design);
      localStorage.setItem(MODE_KEY, mode);
    } catch {
      // Trình duyệt chặn lưu: vẫn áp dụng trong phiên hiện tại.
    }
  }, [design, mode]);

  useEffect(() => {
    if (!open) return;
    container.current?.querySelector<HTMLInputElement>("input:checked")?.focus();
    const closeOutside = (event: PointerEvent) => {
      if (!container.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", closeOutside);
    return () => document.removeEventListener("pointerdown", closeOutside);
  }, [open]);

  return <div className="appearance-menu" ref={container}
    onBlur={(event) => {
      if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget as Node)) setOpen(false);
    }}
    onKeyDown={(event) => {
      if (event.key === "Escape" && open) {
        event.preventDefault();
        event.stopPropagation();
        setOpen(false);
        trigger.current?.focus();
      }
    }}>
    <button ref={trigger} type="button" className="btn ghost icon appearance-trigger"
      onClick={() => setOpen((value) => !value)}
      title={t("appearance.title")} aria-label={t("appearance.title")}
      aria-haspopup="dialog" aria-expanded={open} aria-controls={open ? id : undefined}>
      <ModeIcon size={20} />
    </button>
    {open && <div className="appearance-panel" id={id} role="dialog" aria-labelledby={`${id}-title`}>
      <h2 id={`${id}-title`}>{t("appearance.title")}</h2>
      <fieldset>
        <legend>{t("appearance.design")}</legend>
        <div className="appearance-designs">
          {(["classic", "workspace"] as const).map((value) => <label key={value} className="appearance-design">
            <input type="radio" name={`${id}-design`} value={value} checked={design === value} onChange={() => setDesign(value)} />
            <span className={`appearance-swatch ${value}`} aria-hidden="true" />
            <span><strong>{t(`appearance.${value}`)}</strong><small>{t(`appearance.${value}.hint`)}</small></span>
          </label>)}
        </div>
      </fieldset>
      <fieldset>
        <legend>{t("appearance.mode")}</legend>
        <div className="appearance-modes">
          {(["light", "dark", "system"] as const).map((value) => {
            const Icon = value === "light" ? Sun : value === "dark" ? Moon : Monitor;
            return <label key={value}>
              <input type="radio" name={`${id}-mode`} value={value} checked={mode === value} onChange={() => setMode(value)} />
              <Icon size={16} aria-hidden="true" /><span>{t(`appearance.${value}`)}</span>
            </label>;
          })}
        </div>
      </fieldset>
    </div>}
  </div>;
}
