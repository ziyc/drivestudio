"""Manifest tái lập một thí nghiệm: đủ thông tin để chạy lại các run trên máy khác và đối chiếu.

File này chứa:
- ``sha256``: băm file (đọc từng khối, dùng được cho checkpoint vài GB).
- ``changed_params``: tham số stage khác giá trị mặc định của ``Params`` của stage.
- ``reproduce_command``: lệnh ``d2s run start`` dựng lại plan của run (approach, preset, tuỳ
  chọn approach và tham số stage khác mặc định, dạng ``--set``).
- ``collect``: manifest của một run: cảnh, split, approach, stage (tham số, khoá cache), commit
  code và GPU từ ``env.json``, băm của ``manifest.yaml`` của cảnh, file split và checkpoint cuối.
- ``main``: ``python -m drive2sim.scripts.repro_manifest <run_id>... [--out f.json] [--no-hash]``.

Dùng khi bàn giao kết quả chạy ở máy thuê: ghi manifest cạnh benchmark, lần chạy lại so commit,
băm dữ liệu đầu vào và băm checkpoint với manifest. Không kiểm lại môi trường (gói, phiên bản
thư viện): phần đó do ``env.json`` và trang Môi trường.
"""

import argparse
import hashlib
import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

from drive2sim.core import files
from drive2sim.core.schema import RunRecord
from drive2sim.engine.registry import REGISTRY, StageRegistry, load_builtin_stages
from drive2sim.engine.workdir import Workdir

MANIFEST_VERSION = "d2s-repro/0.1"
CHECKPOINT = "checkpoint_final.pth"


def sha256(path: Path, block: int = 1 << 20) -> str:
    """Băm SHA-256 của file, đọc từng khối ``block`` byte."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def changed_params(
    stage_id: str, params: dict[str, Any], registry: StageRegistry = REGISTRY
) -> dict[str, Any]:
    """Tham số khác mặc định của stage.

    So từng trường có giá trị mặc định của ``Params`` (trường bắt buộc luôn giữ); stage không còn
    trong bảng thì giữ mọi tham số.
    """
    if stage_id not in registry:
        return dict(params)
    from pydantic_core import to_jsonable_python

    fields = registry.get(stage_id).Params.model_fields
    out = {}
    for key, value in params.items():
        field = fields.get(key)
        if field is None or field.is_required():
            out[key] = value
            continue
        default = to_jsonable_python(field.get_default(call_default_factory=True))
        if default != value:
            out[key] = value
    return out


def _value(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def reproduce_command(record: RunRecord, stage_params: dict[str, dict[str, Any]]) -> str:
    """Lệnh ``d2s run start`` dựng lại plan của run.

    Args:
        record: ``run.json`` của run.
        stage_params: Tham số khác mặc định của từng stage, như ``changed_params``.
    """
    approach = record.approach
    parts = ["d2s", "run", "start", approach.approach_id, "--scene", record.scene_id]
    parts += ["--split", record.split_id]
    if approach.preset:
        parts += ["--preset", approach.preset]
    if approach.quick:
        parts.append("--quick")
    for key, value in sorted(approach.options.items()):
        parts += ["--set", f"{key}={_value(value)}"]
    for stage_id, params in stage_params.items():
        for key, value in sorted(params.items()):
            parts += ["--set", f"{stage_id}.{key}={_value(value)}"]
    return shlex.join(parts)


def collect(run_dir: Path, workdir: Workdir, hash_checkpoint: bool = True) -> dict[str, Any]:
    """Manifest của một run.

    Args:
        run_dir: Thư mục run.
        workdir: Thư mục làm việc chứa ``data/``.
        hash_checkpoint: Băm ``checkpoint_final.pth`` (chậm với file lớn).
    """
    record = files.load(run_dir / "d2s" / "run.json", RunRecord)
    env_path = run_dir / "d2s" / "env.json"
    env = json.loads(env_path.read_text(encoding="utf-8")) if env_path.is_file() else {}
    scene_dir = workdir.scene_dir(record.scene_id)
    inputs: dict[str, Optional[str]] = {}
    for name, path in (
        ("scene_manifest", scene_dir / "manifest.yaml"),
        ("split", workdir.split_path(record.scene_id, record.split_id)),
    ):
        inputs[name] = sha256(path) if path.is_file() else None
    checkpoints = sorted((run_dir / "d2s" / "stages").glob(f"train.*/{CHECKPOINT}"))
    checkpoint = None
    if checkpoints:
        path = checkpoints[0]
        checkpoint = {
            "path": path.relative_to(run_dir).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path) if hash_checkpoint else None,
        }
    # Tham số stage trùng tên và giá trị với tuỳ chọn approach do chính tuỳ chọn đó sinh ra.
    options = record.approach.options
    stage_params = {
        s.stage_id: {
            key: value
            for key, value in changed_params(s.stage_id, s.params).items()
            if options.get(key, object()) != value
        }
        for s in record.stages
    }
    stage_params = {key: value for key, value in stage_params.items() if value}
    return {
        "run_id": record.run_id,
        "status": record.status,
        "scene_id": record.scene_id,
        "split_id": record.split_id,
        "approach": record.approach.model_dump(mode="json"),
        # Commit của lần chạy gần nhất của run (env.json ghi đè mỗi lần chạy, kể cả lần chỉ xuất
        # lại một stage), không nhất thiết là commit lúc train.
        "code_commit": env.get("code_commit"),
        "gpu": env.get("gpu"),
        "inputs_sha256": inputs,
        "checkpoint": checkpoint,
        "stages": [
            {
                "stage_id": s.stage_id,
                "status": s.status,
                "cache_key": s.cache_key,
                "params": s.params,
            }
            for s in record.stages
        ],  # fmt: skip
        "reproduce": reproduce_command(record, stage_params),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm vào dòng lệnh."""
    parser = argparse.ArgumentParser(prog="repro_manifest")
    parser.add_argument("run_ids", nargs="+")
    parser.add_argument("--workdir", type=Path, help="mặc định D2S_WORKDIR hoặc thư mục hiện tại")
    parser.add_argument("--out", type=Path, help="ghi manifest JSON ra file này")
    parser.add_argument("--no-hash", action="store_true", help="không băm checkpoint")
    args = parser.parse_args(argv)
    load_builtin_stages()
    workdir = Workdir.from_env(str(args.workdir) if args.workdir else None)
    runs = [
        collect(workdir.find_run(run_id), workdir, not args.no_hash) for run_id in args.run_ids
    ]
    manifest = {"schema_version": MANIFEST_VERSION, "runs": runs}
    if args.out:
        args.out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    for run in runs:
        print(f"# {run['run_id']} (commit {run['code_commit']})\n{run['reproduce']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
