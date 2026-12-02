// Trình bày kết quả chunked do engine gộp; không tính lại metric hoặc xếp hạng ở trình duyệt.
import { BarChart3 } from "lucide-react";
import type { BenchmarkChunkedGroup } from "../api/generated/benchresult";
import { useI18n } from "../i18n";
import { href } from "../router";
import { duration, fixed, Note, Panel } from "./ui";

export function ChunkedResults({ group }: { group: BenchmarkChunkedGroup }) {
  const { t } = useI18n();
  const trackKey = `benchmark.track.${group.bench_track}`;
  const trackName = t(trackKey) === trackKey ? group.bench_track : t(trackKey);
  const seams = group.seams ?? [];
  const hasCost = group.train_s_per_100m != null || group.ply_mb_per_100m != null;
  return <Panel
    title={group.label}
    sub={`${trackName} · ${group.scene_id}`}
    tools={
      group.chunks.length > 0 ? (
        <a className="btn sm" href={href({ page: "compare", sceneId: group.scene_id, runIds: group.chunks.map((chunk) => chunk.run_id) })}>
          <BarChart3 size={15} />
          {t("benchmark.group.compare")}
        </a>
      ) : undefined
    }
  >
    <div className="stack" style={{ gap: 12 }}>
      <Note>{t("workspace.chunk.hint")}</Note>
      {(group.warnings ?? []).length > 0 && (
        <Note
          kind="warn"
          title={
            (group.warnings?.length ?? 0) > 1
              ? `${t("benchmark.warnings.title")} (${group.warnings!.length})`
              : t("benchmark.warnings.title")
          }
        >
          {(group.warnings?.length ?? 0) === 1 ? (
            group.warnings![0]
          ) : (
            <ul>
              {(group.warnings ?? []).map((warning, index) => (
                <li key={index}>{warning}</li>
              ))}
            </ul>
          )}
        </Note>
      )}
      <dl className="chunk-summary">
        <div><dt>PSNR ↑</dt><dd>{group.psnr == null ? "–" : `${fixed(group.psnr)} dB`}</dd></div>
        <div><dt>SSIM ↑</dt><dd>{fixed(group.ssim, 4)}</dd></div>
        <div><dt>LPIPS ↓</dt><dd>{fixed(group.lpips, 4)}</dd></div>
        <div><dt>{t("benchmark.col.avg")}</dt><dd>{fixed(group.avg_error, 4)}</dd></div>
        <div><dt>{t("workspace.chunk.distance")}</dt><dd>{group.distance_m == null ? "–" : `${fixed(group.distance_m, 1)} m`}</dd></div>
        <div><dt>{t("workspace.chunk.time")}</dt><dd>{group.train_time_s == null ? "–" : duration(group.train_time_s)}</dd></div>
        <div><dt>{t("workspace.chunk.frames")}</dt><dd>{group.frames_measured ?? 0}</dd></div>
      </dl>
      {!group.frames_measured && <Note kind="warn">{t("workspace.chunk.missing")}</Note>}
      {group.chunks.length > 0 && <div className="table-wrap"><table className="benchmark-table"><thead><tr>
        <th>{t("runs.table.run")}</th><th>{t("runs.table.split")}</th><th>{t("workspace.chunk.range")}</th>
        <th className="num">PSNR ↑</th><th className="num">{t("benchmark.col.train")}</th><th className="num">VRAM</th><th>GPU</th>
      </tr></thead><tbody>{group.chunks.map((chunk) => <tr key={chunk.run_id}>
        <td><a className="run-name" href={href({ page: "run", runId: chunk.run_id })}>{chunk.approach_id}</a><span className="run-id">{chunk.run_id}</span></td>
        <td className="nowrap">{chunk.split_id}</td><td className="nowrap">{chunk.frame_range.map(String).join(" – ")}</td>
        <td className="num">{fixed(chunk.psnr)}</td><td className="num nowrap">{chunk.train_time_s == null ? "–" : duration(chunk.train_time_s)}</td>
        <td className="num nowrap">{chunk.peak_vram_mb == null ? "–" : `${chunk.peak_vram_mb} MB`}</td><td className="nowrap">{chunk.gpu ?? "–"}</td>
      </tr>)}</tbody></table></div>}
      {seams.length > 0 && <>
        <h3>{t("workspace.chunk.seams")}</h3>
        <div className="table-wrap"><table className="benchmark-table"><thead><tr>
          <th>#</th><th>{t("workspace.chunk.overlap")}</th><th className="num">{t("workspace.chunk.position")}</th>
          <th className="num">{t("workspace.chunk.near")}</th><th className="num">{t("workspace.chunk.drop")}</th><th className="num">{t("workspace.chunk.frames")}</th>
        </tr></thead><tbody>{seams.map((seam) => <tr key={seam.index}>
          <td>{seam.index} / {seam.index + 1}</td><td>{seam.overlap?.map(String).join(" – ") ?? "–"}</td>
          <td className="num">{fixed(seam.at_m, 1)}</td><td className="num">{fixed(seam.psnr_near)}</td>
          <td className="num">{fixed(seam.drop_db)}</td><td className="num">{seam.num_frames}</td>
        </tr>)}</tbody></table></div>
      </>}
      {hasCost && <dl className="facts">
        <div><dt>{t("benchmark.col.train_100m")}</dt><dd>{group.train_s_per_100m == null ? "–" : duration(group.train_s_per_100m)}</dd></div>
        <div><dt>{t("benchmark.col.ply_100m")}</dt><dd>{group.ply_mb_per_100m == null ? "–" : `${fixed(group.ply_mb_per_100m)} MB`}</dd></div>
      </dl>}
    </div>
  </Panel>;
}
