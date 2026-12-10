// Mức sẵn sàng theo dữ liệu của cảnh; không thay thế /check của cấu hình và split cụ thể.
import type { MethodReadiness } from "../api/types";
import { useI18n } from "../i18n";
import { Note } from "./ui";

export function ReadinessList({ items }: { items: MethodReadiness[] }) {
  const { t } = useI18n();
  return <div className="readiness-list">
    <p className="small muted">{t("workspace.ready.hint")}</p>
    {items.length === 0 && <Note>{t("workspace.ready.empty")}</Note>}
    {items.map((item) => <div className="readiness-item" key={item.approach_id}>
      <div className="row wrap"><strong>{item.name}</strong>
        <span className={`status check-${item.status === "ready" ? "info" : item.status === "ready_with_warnings" ? "warning" : "error"}`}>
          {t(`scene.readiness.status.${item.status}`)}
        </span>
      </div>
      {[...item.reasons, ...item.warnings].map((message, index) => <p className="small muted" key={index}>{message}</p>)}
      {Object.keys(item.recommended_options ?? {}).length > 0 && <p className="small muted">
        {Object.entries(item.recommended_options).map(([key, value]) => `${key}=${String(value)}`).join(" · ")}
      </p>}
      {item.camera_subset && <p className="small muted">{item.camera_subset.join(", ")}</p>}
    </div>)}
  </div>;
}
