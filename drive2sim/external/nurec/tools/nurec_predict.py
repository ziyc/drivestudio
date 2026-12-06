"""Chạy ``run_inference.py`` của Instant NuRec mà không để các lượt ghi đè PLY của nhau.

Dùng::

    python nurec_predict.py <các tham số của run_inference.py>

NuRec dựng mỗi lượt 8 đoạn (``predict_batch_size``), và với ``--merge`` mỗi lượt ghi PLY đã ghép
ra cùng một tên ``<sequence>.ply``: clip hơn 8 đoạn chỉ còn đoạn đường của lượt cuối. Dựng cả
clip trong một lượt thì bước ghép hết VRAM (29 đoạn: hơn 47 GB). Script này đổi tên đầu ra của
mỗi lượt ngay khi lượt đó ghi xong thành ``<sequence>_partNN.*``; stage ``train.nurec`` ghép các
phần lại thành một PLY cho cả clip.

``--no-voxelize`` (của drive2sim, không chuyển cho NuRec): vẫn ghép các đoạn (``--merge``) nhưng
bỏ bước voxel hoá lớp tĩnh, nên giữ mọi Gaussian model dự đoán thay vì gộp về ``--n-gaussians``.
NuRec gắn voxel hoá với ``--merge`` (``PrimitiveMergeConfig.enable_voxelization = merge``), nên
script thay ``KelvinPrimitiveMerge._maybe_voxelize_static_layer`` bằng hàm trả nguyên đầu vào.

``--context-frames <file>`` chỉ cho phép sampler chọn timestamp ảnh train của từng camera.
Clip đầy đủ và chỉ số ảnh gốc được giữ cho đánh giá; wrapper không chuyển cờ này cho NuRec.

Chạy bằng Python của venv NuRec, thư mục làm việc là thư mục mã NuRec.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

PART_TAG = "_part"
NO_VOXELIZE = "--no-voxelize"
CONTEXT_FRAMES = "--context-frames"


# Mỗi lần sampler giới hạn chạy, nó ghi các ảnh đã chọn (camera<TAB>timestamp) vào file này.
# NuRec lấy mẫu trong tiến trình con của DataLoader (fork), nên biến đếm trong bộ nhớ không về tới
# tiến trình chính; file thì về. Rỗng sau khi dựng xong là patch không ăn.
CONTEXT_LOG: list[Path] = []


def restrict_context_sampler(sampler_type: type, allowed: dict[str, list[int]]) -> None:
    """Giới hạn context trước khi tìm ảnh gần nhất, rồi trả chỉ số trong clip đầy đủ.

    Args:
        sampler_type: Lớp sampler của revision NuRec đã chốt; thay phương thức trên lớp này.
        allowed: Timestamp micro giây của ảnh train, theo tên sensor NCore.

    Raises:
        ValueError: Khi sensor đang lấy mẫu không có ảnh train hợp lệ trong clip.
    """
    import numpy as np

    original = sampler_type.sample_frame_batch

    def sample(
        self: object,
        sample_idx: int,
        camera_frame_timestamps_us: dict[str, np.ndarray],
        time_intervals: list[object],
        rng: object = None,
    ) -> dict[str, list[int]]:
        """Lấy context trên tập train rồi đổi chỉ số về mảng timestamp chưa lọc.

        Args:
            self: Sampler NuRec đang chạy.
            sample_idx: Chỉ số đoạn trong clip.
            camera_frame_timestamps_us: Timestamp đầy đủ của từng camera.
            time_intervals: Các khoảng thời gian có pose và ảnh mà NuRec đã chọn.
            rng: Bộ sinh ngẫu nhiên của NuRec, hoặc ``None`` để giữ mặc định.

        Returns:
            Chỉ số ảnh trong clip gốc, theo camera và thứ tự context.

        Raises:
            ValueError: Nếu camera không còn ảnh train để chọn.
        """
        indices = {}
        restricted = {}
        for camera, timestamps in camera_frame_timestamps_us.items():
            keep = np.flatnonzero(np.isin(timestamps, allowed.get(camera, [])))
            if not len(keep):
                raise ValueError(f"NuRec context {camera}: không có ảnh train được phép chọn")
            indices[camera] = keep
            restricted[camera] = timestamps[keep]
        sampled = original(self, sample_idx, restricted, time_intervals, rng)
        chosen = {
            camera: [int(indices[camera][index]) for index in frames]
            for camera, frames in sampled.items()
        }
        if CONTEXT_LOG:
            with CONTEXT_LOG[0].open("a", encoding="utf-8") as log:
                for camera, frames in chosen.items():
                    times = camera_frame_timestamps_us[camera]
                    log.writelines(f"{camera}\t{int(times[i])}\n" for i in frames)
        return chosen

    sampler_type.sample_frame_batch = sample


def check_context_log(path: Path, allowed: dict[str, list[int]]) -> str:
    """Lỗi của file ghi context (rỗng: sampler không chạy; ảnh ngoài tập train), hoặc ``""``."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    if not lines:
        return "sampler giới hạn context không được gọi lần nào"
    allowed_sets = {camera: set(times) for camera, times in allowed.items()}
    outside = []
    for line in lines:
        camera, time = line.split("\t")
        if int(time) not in allowed_sets.get(camera, set()):
            outside.append(line)
    if outside:
        return f"{len(outside)} ảnh context ngoài tập train, ví dụ {outside[0]}"
    return ""


def rename_outputs(ply_dir: Path, part: int) -> list[Path]:
    """Đổi ``<sequence>.<đuôi>`` trong từng thư mục sequence thành ``<sequence>_partNN.<đuôi>``.

    Returns:
        Các file sau khi đổi tên.
    """
    renamed = []
    for sequence_dir in sorted(p for p in ply_dir.glob("*") if p.is_dir()):
        stem = sequence_dir.name
        for path in sorted(sequence_dir.iterdir()):
            if path.name.startswith(stem + "."):
                target = path.with_name(f"{stem}{PART_TAG}{part:02d}{path.name[len(stem) :]}")
                path.rename(target)
                renamed.append(target)
    return renamed


def main() -> int:
    """Chạy NuRec với context chỉ gồm ảnh train và giữ đầu ra riêng của từng lượt."""
    sys.path.insert(0, str(Path.cwd()))
    from instant_nurec import cli
    from instant_nurec.model import system as system_module

    cls = system_module.GaussiansInstantNuRecSystem
    original = cls.on_predict_batch_end
    parts = [0]

    def on_predict_batch_end(self: object, outputs: object, batch: object) -> None:
        original(self, outputs, batch)
        renamed = rename_outputs(Path(self.out_dir) / self.run_id / "ply", parts[0])
        print(f"Part {parts[0]:02d}: {len(renamed)} file", flush=True)
        parts[0] += 1

    cls.on_predict_batch_end = on_predict_batch_end
    args = sys.argv[1:]
    if CONTEXT_FRAMES in args:
        from instant_nurec.datasets import samplers

        index = args.index(CONTEXT_FRAMES)
        allowed = json.loads(Path(args[index + 1]).read_text(encoding="utf-8"))
        CONTEXT_LOG.append(Path(args[index + 1]).with_suffix(".used.tsv"))
        CONTEXT_LOG[0].unlink(missing_ok=True)
        args = args[:index] + args[index + 2 :]
        for sampler in (
            samplers.AdaptiveSequentialFrameBatchSampler,
            samplers.UniformFrameBatchSampler,
        ):
            restrict_context_sampler(sampler, allowed)
        print("NuRec context chỉ lấy ảnh split.train", flush=True)
    if NO_VOXELIZE in args:
        from instant_nurec.predict import primitive_merge

        args = [a for a in args if a != NO_VOXELIZE]
        primitive_merge.KelvinPrimitiveMerge._maybe_voxelize_static_layer = (
            lambda self, primitive: primitive
        )
        print("Không giới hạn số Gaussian: bỏ bước voxel hoá khi ghép", flush=True)
    code = cli.main(args)
    if CONTEXT_LOG:
        problem = check_context_log(CONTEXT_LOG[0], allowed)
        if problem:
            print(f"LỖI: {problem}; context có thể chứa khung test", flush=True)
            return code or 3
        used = len(CONTEXT_LOG[0].read_text(encoding="utf-8").splitlines())
        print(f"Context chỉ ảnh train: {used} ảnh, ghi ở {CONTEXT_LOG[0].name}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
