// So sánh số đo trước và sau vòng Fixer của một run NuRec (eval.ncore ghi fixer_compare.json khi
// train.nurec_refine có fixer: true). Cùng khung test, cùng cách chấm; PSNR, SSIM cao hơn là tốt,
// LPIPS thấp hơn là tốt.

import type { FixerCompare as Compare, FixerMetrics } from "../api/types";
import { useI18n } from "../i18n";
import { fixed } from "./ui";

const METRICS: { key: keyof FixerMetrics; digits: number; higherBetter: boolean }[] = [
  { key: "psnr", digits: 2, higherBetter: true },
  { key: "ssim", digits: 3, higherBetter: true },
  { key: "lpips", digits: 3, higherBetter: false },
];

function Cell({ before, after, digits, higherBetter }: {
  before: number | null | undefined;
  after: number | null | undefined;
  digits: number;
  higherBetter: boolean;
}) {
  if (before == null || after == null) return <td className="num">–</td>;
  const delta = after - before;
  const better = higherBetter ? delta > 0 : delta < 0;
  const sign = delta > 0 ? "+" : "";
  return (
    <td className="num">
      {fixed(before, digits)} → {fixed(after, digits)}{" "}
      <span className={delta === 0 ? "muted" : better ? "text-ok" : "text-bad"}>
        ({sign}
        {fixed(delta, digits)})
      </span>
    </td>
  );
}

export function FixerCompare({ data }: { data: Compare }) {
  const { t } = useI18n();
  const rows: { label: string; before: FixerMetrics | null; after: FixerMetrics | null }[] = [
    { label: t("run.fixer.overall"), before: data.before.overall, after: data.after.overall },
    ...Object.keys(data.after.per_camera).map((camera) => ({
      label: camera,
      before: data.before.per_camera[camera] ?? null,
      after: data.after.per_camera[camera],
    })),
  ];
  if (data.after.shifted) {
    rows.push({ label: t("run.fixer.shifted"), before: data.before.shifted, after: data.after.shifted });
  }
  return (
    <section className="stack" style={{ gap: 8 }}>
      <h3>{t("run.fixer.title")}</h3>
      <p className="small muted">{t("run.fixer.hint")}</p>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>{t("common.camera")}</th>
              <th className="num">PSNR</th>
              <th className="num">SSIM</th>
              <th className="num">LPIPS</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.label}>
                <td>{row.label}</td>
                {METRICS.map((m) => (
                  <Cell
                    key={m.key}
                    before={row.before?.[m.key]}
                    after={row.after?.[m.key]}
                    digits={m.digits}
                    higherBetter={m.higherBetter}
                  />
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
