// Trình bày kết quả chunked do engine gộp; không tính lại metric hoặc xếp hạng ở trình duyệt.
import type { BenchmarkChunkedGroup } from "../api/generated/benchresult";
import { useI18n } from "../i18n";
import { href } from "../router";
import { duration, fixed, Note, Panel } from "./ui";

export function ChunkedResults({ group }: { group: BenchmarkChunkedGroup }) {
  const { t } = useI18n();
  return <Panel title={group.label} sub={`${group.bench_track} · ${group.scene_id}`}>
    <div className="stack">
      <Note>{t("workspace.chunk.hint")}</Note>
      {(group.warnings ?? []).map((warning, index) => <Note key={index} kind="warn">{warning}</Note>)}
      <dl className="chunk-summary">
        <div><dt>PSNR ↑</dt><dd>{fixed(group.psnr)} dB</dd></div>
        <div><dt>SSIM ↑</dt><dd>{fixed(group.ssim, 4)}</dd></div>
        <div><dt>LPIPS ↓</dt><dd>{fixed(group.lpips, 4)}</dd></div>
        <div><dt>Avg ↓</dt><dd>{fixed(group.avg_error, 4)}</dd></div>
        <div><dt>{t("workspace.chunk.distance")}</dt><dd>{group.distance_m == null ? "–" : `${fixed(group.distance_m, 1)} m`}</dd></div>
        <div><dt>{t("workspace.chunk.time")}</dt><dd>{group.train_time_s == null ? "–" : duration(group.train_time_s)}</dd></div>
        <div><dt>{t("workspace.chunk.frames")}</dt><dd>{group.frames_measured ?? 0}</dd></div>
      </dl>
      {!group.frames_measured && <Note kind="warn">{t("workspace.chunk.missing")}</Note>}
      <div className="table-wrap"><table><thead><tr>
        <th>{t("runs.table.run")}</th><th>{t("runs.table.split")}</th><th>{t("workspace.chunk.range")}</th>
        <th className="num">PSNR ↑</th><th className="num">{t("benchmark.col.train")}</th><th className="num">VRAM</th><th>GPU</th>
      </tr></thead><tbody>{group.chunks.map((chunk) => <tr key={chunk.run_id}>
        <td><a className="run-name" href={href({ page: "run", runId: chunk.run_id })}>{chunk.approach_id}</a><span className="run-id">{chunk.run_id}</span></td>
        <td>{chunk.split_id}</td><td>{chunk.frame_range.map(String).join(" – ")}</td>
        <td className="num">{fixed(chunk.psnr)}</td><td className="num">{chunk.train_time_s == null ? "–" : duration(chunk.train_time_s)}</td>
        <td className="num">{chunk.peak_vram_mb == null ? "–" : `${chunk.peak_vram_mb} MB`}</td><td>{chunk.gpu ?? "–"}</td>
      </tr>)}</tbody></table></div>
      <h3>{t("workspace.chunk.seams")}</h3>
      {(group.seams ?? []).length > 0 && <div className="table-wrap"><table><thead><tr>
        <th>#</th><th>{t("workspace.chunk.overlap")}</th><th className="num">{t("workspace.chunk.position")}</th>
        <th className="num">{t("workspace.chunk.near")}</th><th className="num">{t("workspace.chunk.drop")}</th><th className="num">{t("workspace.chunk.frames")}</th>
      </tr></thead><tbody>{(group.seams ?? []).map((seam) => <tr key={seam.index}>
        <td>{seam.index} / {seam.index + 1}</td><td>{seam.overlap?.map(String).join(" – ") ?? "–"}</td>
        <td className="num">{fixed(seam.at_m, 1)}</td><td className="num">{fixed(seam.psnr_near)}</td>
        <td className="num">{fixed(seam.drop_db)}</td><td className="num">{seam.num_frames}</td>
      </tr>)}</tbody></table></div>}
      <dl className="facts">
        <div><dt>{t("benchmark.col.train_100m")}</dt><dd>{group.train_s_per_100m == null ? "–" : duration(group.train_s_per_100m)}</dd></div>
        <div><dt>{t("benchmark.col.ply_100m")}</dt><dd>{fixed(group.ply_mb_per_100m)} MB</dd></div>
      </dl>
      <a className="btn" href={href({ page: "compare", sceneId: group.scene_id, runIds: group.chunks.map((chunk) => chunk.run_id) })}>{t("nav.menu.compare")}</a>
    </div>
  </Panel>;
}
