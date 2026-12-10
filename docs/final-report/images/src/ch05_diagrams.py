"""Sơ đồ chương 5 (drive2sim): kiến trúc 5 thành phần và luồng stage.
Chạy: python ch05_diagrams.py  -> ../kien-truc-drive2sim.pdf, ../luong-stage-drive2sim.pdf
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent.parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
INK, MUTED, LINE = "#1F2933", "#52606D", "#7B8794"
ACC, ACC_BG = "#1F4E79", "#E8EEF5"
GRN_BG, GRN = "#EAF3EC", "#2F6B3F"
ORG_BG, ORG = "#FBF1E6", "#9A5B13"


def box(ax, x, y, w, h, title, body="", fc="white", ec=LINE, tc=INK, lw=0.9, ts=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw))
    if body:
        ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=ts,
                fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h - 0.52, body, ha="center", va="top", fontsize=7.6,
                color=MUTED, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=ts,
                fontweight="bold", color=tc)


def arrow(ax, p, q, both=False, color=LINE, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>",
                                 mutation_scale=9, lw=0.9, color=color, ls=ls,
                                 shrinkA=0, shrinkB=0))


def architecture():
    fig, ax = plt.subplots(figsize=(10.4, 6.3))
    ax.set_xlim(0, 15.2); ax.set_ylim(0, 9.2); ax.axis("off")
    # giao diện
    box(ax, 4.2, 8.0, 6.8, 0.9, "Giao diện: CLI d2s  ·  Studio (web)", fc=ACC_BG, ec=ACC, tc=ACC)
    arrow(ax, (7.6, 8.0), (7.6, 7.35))
    # lõi điều phối
    box(ax, 1.0, 6.25, 13.2, 1.1, "Lõi điều phối (Orchestration Engine)",
        "kiểm tra tương thích · dựng chuỗi stage · thực thi, lưu đệm, khôi phục · quản lý artifact",
        fc=ACC, ec=ACC, tc="white")
    ax.texts[-1].set_color("#DCE6F0")
    # đầu vào
    box(ax, 0.0, 2.35, 2.3, 2.3, "Dữ liệu thực",
        "Waymo, nuScenes,\nKITTI-360, PandaSet,\nnuPlan, PHENIKAA,\ndữ liệu tự thu", fc="#F5F7FA")
    xs = [2.9, 5.95, 9.0, 12.05]
    W, H, Y = 2.75, 2.3, 2.35
    comps = [("A. Tầng dữ liệu", "nhận diện, chuẩn hóa,\nkiểm tra, bổ sung\n(vùng che, SMPL)"),
             ("B. Tích hợp\nphương pháp", "\n\nDriveStudio · NuRec\nMCGS-SLAM · XSIM\n3DGS / 3DGUT / 3DGEER"),
             ("C. Xuất cảnh", "PLY · gói cảnh chung\n(nền, xe, người,\ntrời, camera)"),
             ("E. Tích hợp\nmô phỏng", "\n\nrendering server\ngRPC · OpenDRIVE\nđồng bộ CARLA")]
    for x, (t, b) in zip(xs, comps):
        box(ax, x, Y, W, H, t, b)
        arrow(ax, (x + W / 2, 6.25), (x + W / 2, Y + H), both=True)
    arrow(ax, (2.3, Y + H / 2), (xs[0], Y + H / 2))
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + W, Y + H / 2), (b, Y + H / 2))
    # đánh giá
    box(ax, 5.95, 0.15, 5.8, 1.45, "D. Đánh giá",
        "PSNR · SSIM · LPIPS trên vùng ảnh hợp lệ\nR1–R8 · theo camera, vùng ảnh, đoạn đường",
        fc=GRN_BG, ec=GRN, tc=GRN)
    arrow(ax, (xs[1] + W / 2, Y), (xs[1] + W / 2, 1.6))
    arrow(ax, (xs[2] + W / 2, Y), (xs[2] + W / 2, 1.6))
    # CARLA
    box(ax, 12.35, 0.15, 2.15, 1.45, "CARLA", "môi trường vật lý,\nxe và người NPC", fc=ORG_BG, ec=ORG, tc=ORG)
    arrow(ax, (xs[3] + W / 2, Y), (xs[3] + W / 2, 1.6), both=True)
    fig.savefig(OUT / "kien-truc-drive2sim.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / "src" / "kien-truc-drive2sim.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def stage_flow():
    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    ax.set_xlim(0, 15.2); ax.set_ylim(0, 7.0); ax.axis("off")
    box(ax, 0.0, 3.0, 2.3, 1.9, "Cảnh + split",
        "ảnh, pose, calib,\nLiDAR, hộp bao;\nkhung train / test", fc="#F5F7FA")
    box(ax, 2.9, 5.9, 9.4, 0.9, "Lần chạy = cảnh + split + phương pháp + tùy chọn  →  resolve chuỗi stage",
        fc=ACC_BG, ec=ACC, tc=ACC, ts=8.5)
    ax.add_patch(FancyBboxPatch((2.9, 2.85), 9.4, 2.2, boxstyle="round,pad=0,rounding_size=0.08",
                                fc="white", ec=ACC, lw=0.9, ls="--"))
    arrow(ax, (7.6, 5.9), (7.6, 5.05))
    names = [("prep.*", "vùng che,\nSMPL, ncore"), ("init.*", "khởi tạo\nđộ sâu"),
             ("train.*", "tái tạo\ncảnh"), ("eval.*", "đo trên\nảnh giữ lại"),
             ("export.*", "PLY, gói,\nvideo")]
    sw, gap, x0 = 1.62, 0.3, 3.1
    for i, (t, b) in enumerate(names):
        x = x0 + i * (sw + gap)
        box(ax, x, 3.1, sw, 1.7, t, b, ts=8.3)
        if i:
            arrow(ax, (x - gap, 3.95), (x, 3.95))
    arrow(ax, (2.3, 3.95), (2.9, 3.95))
    box(ax, 12.9, 3.0, 2.3, 1.9, "Kết quả",
        "checkpoint, metric,\nPLY, gói cảnh,\nvideo, nhật ký", fc=GRN_BG, ec=GRN, tc=GRN)
    arrow(ax, (12.3, 3.95), (12.9, 3.95))
    # worker
    tx = x0 + 2 * (sw + gap) + sw / 2
    box(ax, tx - 2.6, 1.55, 2.4, 0.85, "DriveStudio", ts=7.4)
    box(ax, tx + 0.2, 1.55, 2.4, 0.85, "Worker ngoài", ts=7.4)
    ax.plot([tx - 1.4, tx - 1.4, tx + 1.4, tx + 1.4], [2.4, 2.65, 2.65, 2.4], color=LINE, lw=0.9)
    arrow(ax, (tx, 2.65), (tx, 3.1))
    # cache
    box(ax, 0.6, 0.0, 14.0, 0.9, "Lưu đệm dùng chung (prep, init)  ·  trạng thái lần chạy  ·  artifact  ·  nhật ký",
        fc=GRN_BG, ec=GRN, tc=GRN, ts=8.3)
    for i in (0, 1, 3, 4):
        x = x0 + i * (sw + gap) + sw / 2
        arrow(ax, (x, 3.1), (x, 0.9), both=True)
    fig.savefig(OUT / "luong-stage-drive2sim.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / "src" / "luong-stage-drive2sim.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def carla_flow():
    fig, ax = plt.subplots(figsize=(10.4, 4.6))
    ax.set_xlim(0, 15.2); ax.set_ylim(0, 6.8); ax.axis("off")
    box(ax, 0.0, 4.2, 2.5, 1.9, "Lần chạy", "DriveStudio (gói)\nhoặc NuRec (PLY)", fc="#F5F7FA")
    box(ax, 3.1, 4.2, 3.0, 1.9, "Gói cảnh chung", "export.preview\nGaussian, actor, trời,\ncamera, mốc thời gian")
    box(ax, 3.1, 1.6, 3.0, 1.9, "Lớp đường", "bản đồ HD (nuPlan)\nhoặc prep.road (LiDAR)\nhoặc bám quỹ đạo")
    box(ax, 6.9, 2.9, 2.9, 2.1, "scene.usdz", "quỹ đạo ego, camera,\nactor CONTROLLABLE,\nmap.xodr", fc=ACC_BG, ec=ACC, tc=ACC)
    box(ax, 10.6, 4.4, 4.6, 1.7, "Server dựng ảnh (gRPC)",
        "SensorsimService · --package\ngsplat, không cần môi trường train", fc=ACC, ec=ACC, tc="white")
    ax.texts[-1].set_color("#DCE6F0")
    box(ax, 10.6, 1.3, 4.6, 1.9, "CARLA 1.0", "vật lý, Traffic Manager,\nxe NPC, lái tay (Studio)", fc=ORG_BG, ec=ORG, tc=ORG)
    arrow(ax, (2.5, 5.15), (3.1, 5.15))
    arrow(ax, (6.1, 5.15), (10.6, 5.25))
    arrow(ax, (6.1, 4.6), (6.9, 4.3))
    arrow(ax, (6.1, 2.55), (6.9, 3.4))
    arrow(ax, (9.8, 3.6), (10.6, 2.6))
    ax.add_patch(FancyArrowPatch((12.4, 3.2), (12.4, 4.4), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=INK))
    ax.add_patch(FancyArrowPatch((13.4, 4.4), (13.4, 3.2), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=INK))
    ax.text(12.3, 3.8, "pose camera,\npose xe", ha="right", va="center", fontsize=7.4, color=MUTED)
    ax.text(13.5, 3.8, "ảnh camera", ha="left", va="center", fontsize=7.4, color=MUTED)
    box(ax, 10.6, 0.0, 4.6, 0.85, "Phần lái tự động (chưa có)", fc="white", ec=LINE, tc=MUTED, ts=8)
    ax.patches[-1].set_linestyle("--")
    arrow(ax, (12.9, 0.85), (12.9, 1.3), both=True, ls="--")
    fig.savefig(OUT / "luong-carla-drive2sim.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / "src" / "luong-carla-drive2sim.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture(); stage_flow(); carla_flow()
