"""Kiểm tra executor Kaggle mà không gọi Kaggle thật.

``FakeKaggle`` thay ``KaggleClient``: nhớ dataset đã tạo, chép notebook đã đẩy, trả trạng thái
đặt sẵn, và "chạy" notebook bằng cách dựng output giống notebook thật ghi ra (``runs/``,
``cache/``). File này kiểm tra:
- đẩy lần đầu: upload cảnh một lần, notebook có gói job và đúng commit, ghi ``kaggle.json``;
- dựng thư mục làm việc trên Kaggle từ gói job (``materialize``), kể cả chạy tiếp từ output cũ;
- tải về: ghép ``d2s/`` và cache, giữ ``kaggle.json`` và stage chỉ có trên máy;
- đẩy lần hai: chạy tiếp từ notebook trước; từ chối khi notebook trước còn chạy;
- lệnh CLI ``d2s kaggle status`` và lỗi ``kaggle_failed``.
"""

import builtins
import io
import json
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Optional

import pytest

from drive2sim.cli.main import main
from drive2sim.core import files
from drive2sim.core.schema import SCHEMA_VERSIONS, Manifest, RunRecord, Split
from drive2sim.engine.run import D2S_DIR, RUN_FILE
from drive2sim.engine.workdir import Workdir
from drive2sim.kaggle import client as client_module
from drive2sim.kaggle import executor, packing
from drive2sim.kaggle.bundle import materialize, read_bundle
from drive2sim.kaggle.client import KaggleClient, KaggleError
from tests.drive2sim.samples import MANIFEST, SPLIT

SCENE = MANIFEST["scene_id"]
RUN_ID = "20261113-010203-omnire-ab12"
CACHE_KEY = "prep.smpl@0.1.0-0123abcd"
REAL_RUN_CLI = client_module._run_cli  # lấy lúc nạp file, trước khi conftest chặn lệnh kaggle


@pytest.mark.parametrize("uses_depth", [False, True])
def test_notebook_installs_depth_worker_only_for_depth_plan(
    tmp_path: Path, uses_depth: bool
) -> None:
    bundles = {
        RUN_ID: {
            "run.json": {"stages": [{"stage_id": "init.depth" if uses_depth else "init.lidar"}]}
        }
    }
    notebook = json.loads(executor.build_notebook(bundles, "c0ffee", "https://x/r.git", "b"))
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if "bundles = json.loads" in "".join(cell.get("source", []))
    )
    repo = tmp_path / "repo"
    (repo / "envs").mkdir(parents=True)
    (repo / "envs/install_depth.sh").write_text('touch "installed"\n')

    def run_shell(script: str) -> None:
        subprocess.run(["bash", "-c", script.replace("/kaggle/tmp/repo", str(repo))], check=True)

    source = source.replace("/kaggle/tmp/bundle", str(tmp_path / "bundle"))
    exec(compile(source, "kaggle-depth-bootstrap", "exec"), {"_run_shell": run_shell})
    assert (repo / "installed").exists() == uses_depth


class FakeKaggle(KaggleClient):
    """Kaggle giả, giữ mọi thứ trong bộ nhớ và một thư mục tạm."""

    def __init__(self, root: Path) -> None:
        super().__init__(runner=self._unused)
        self.root = root
        self.datasets: dict[str, list[str]] = {}
        self.kernels: dict[str, dict] = {}
        self.status = "complete"
        self.user = "alice"  # tài khoản lệnh kaggle đang đăng nhập
        # Dataset người dùng tự upload (mô hình SMPL), không do tool tạo.
        self.user_datasets = {"alice/smpl-model", "carol/smpl-model"}

    @staticmethod
    def _unused(command: object) -> None:
        raise AssertionError("FakeKaggle không chạy lệnh")

    def login(self) -> tuple[str, str]:
        """Tài khoản đang đăng nhập, đặt bằng ``self.user``."""
        return self.user, "access_token"

    def username(self) -> str:
        """Tài khoản đang đăng nhập."""
        return self.user

    def dataset_exists(self, slug: str) -> bool:
        """Dataset đã tạo trong bộ nhớ, hoặc người dùng đã upload, chưa."""
        return slug in self.datasets or slug in self.user_datasets

    def dataset_status(self, slug: str) -> str:
        """Dataset giả xử lý xong ngay."""
        return "ready"

    def create_dataset(self, folder: Path) -> None:
        """Nhớ dataset và chép nó vào thư mục input giả."""
        slug = json.loads((folder / "dataset-metadata.json").read_text())["id"]
        self.datasets[slug] = sorted(p.name for p in folder.iterdir())
        shutil.copytree(folder, self.root / "input" / slug.split("/")[1], symlinks=False)

    def push_kernel(self, folder: Path) -> None:
        """Nhớ notebook và metadata đã đẩy."""
        metadata = json.loads((folder / "kernel-metadata.json").read_text())
        notebook = json.loads((folder / "run.ipynb").read_text())
        self.kernels[metadata["id"]] = {"metadata": metadata, "notebook": notebook}

    def kernel_status(self, slug: str) -> str:
        """Trạng thái đặt sẵn."""
        return self.status

    def kernel_output(
        self, slug: str, destination: Path, file_pattern: Optional[str] = None
    ) -> None:
        """Chép output giả; như lệnh kaggle, chỉ file có đường dẫn khớp ``file_pattern``."""
        source = self.root / "output" / slug.split("/")[1]
        for path in source.rglob("*"):
            name = path.relative_to(source).as_posix()
            if path.is_file() and (file_pattern is None or re.search(file_pattern, name)):
                (destination / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination / name)


def make_workdir(root: Path) -> Workdir:
    workdir = Workdir(root)
    scene_dir = workdir.scene_dir(SCENE)
    files.dump(Manifest.model_validate(MANIFEST), scene_dir / "manifest.yaml")
    (scene_dir / "images").mkdir()
    (scene_dir / "images" / "000_0.jpg").write_bytes(b"jpg")
    files.dump(Split.model_validate(SPLIT), workdir.split_path(SCENE, SPLIT["split_id"]))
    run_dir = workdir.run_dir(SCENE, "omnire", RUN_ID)
    record = RunRecord(
        schema_version=SCHEMA_VERSIONS["run"],
        run_id=RUN_ID,
        scene_id=SCENE,
        split_id=SPLIT["split_id"],
        approach={"approach_id": "omnire", "version": "0.1.0", "options": {}},
        level="L1",
        executor="kaggle",
        status="pending",
        stages=[{"stage_id": "prep.smpl", "status": "pending", "params": {}}],
    )
    files.dump(record, run_dir / D2S_DIR / RUN_FILE)
    return workdir


def notebook_bundles(fake: FakeKaggle, kernel: str) -> dict[str, dict]:
    """Lấy các gói job (``{run_id: gói}``) nhúng trong notebook đã đẩy."""
    for cell in fake.kernels[kernel]["notebook"]["cells"]:
        text = "".join(cell["source"])
        if "json.loads(r" in text:
            return json.loads(text.split('r"""')[1].split('"""')[0])
    raise AssertionError("notebook không có gói job")


def notebook_bundle(fake: FakeKaggle, kernel: str) -> dict:
    """Gói job của notebook chỉ có một run."""
    bundles = notebook_bundles(fake, kernel)
    assert len(bundles) == 1
    return next(iter(bundles.values()))


def fake_kaggle_run(
    fake: FakeKaggle, kernel: str, status: str, prev: Optional[str], pack: bool = False
) -> Path:
    """Giả notebook chạy: dựng thư mục làm việc từ gói, ghi kết quả vào output của notebook.

    ``pack``: như notebook mới, gói thêm output vào ``d2s-pack/`` (file rời vẫn giữ).
    """
    bundle_dir = fake.root / "bundle"
    shutil.rmtree(bundle_dir, ignore_errors=True)
    bundle_dir.mkdir()
    for name, content in notebook_bundle(fake, kernel).items():
        (bundle_dir / name).write_text(json.dumps(content))
    input_root = fake.root / "input"
    if prev:
        shutil.copytree(fake.root / "output" / prev.split("/")[1], input_root / prev.split("/")[1])
    working = Workdir(fake.root / "working" / kernel.split("/")[1])
    run_dir = materialize(read_bundle(bundle_dir), working, input_root)
    record = files.load(run_dir / D2S_DIR / RUN_FILE, RunRecord)
    record.status = status
    files.dump(record, run_dir / D2S_DIR / RUN_FILE)
    (working.cache_dir / SCENE / CACHE_KEY).mkdir(parents=True, exist_ok=True)
    (working.cache_dir / SCENE / CACHE_KEY / "artifact.json").write_text("{}")
    output = fake.root / "output" / kernel.split("/")[1]
    shutil.rmtree(output, ignore_errors=True)
    for part in ("runs", "cache"):
        shutil.copytree(working.root / part, output / part)
    if pack:
        packing.pack_output(output)
    return run_dir


def no_kaggle_cli(command: list[str]) -> subprocess.CompletedProcess:
    """Thay lệnh kaggle thật: mọi lệnh đều báo chưa đăng nhập."""
    return subprocess.CompletedProcess(command, 1, "", "401 Unauthorized")


@pytest.fixture()
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Workdir, FakeKaggle]:
    monkeypatch.setattr(
        executor,
        "code_source",
        lambda branch="drive2sim": ("c0ffee" * 6 + "abcd", "https://x/r.git"),
    )
    return make_workdir(tmp_path / "work"), FakeKaggle(tmp_path / "kaggle")


def test_smpl_dataset_defaults_to_logged_in_account(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Không đặt biến: gắn ``<tài khoản đang đăng nhập>/d2s-model-smpl``, đổi theo tài khoản."""
    monkeypatch.delenv("D2S_KAGGLE_SMPL_DATASET", raising=False)
    workdir, fake = setup
    fake.user = "bob"
    fake.user_datasets = {"alice/d2s-model-smpl", "bob/d2s-model-smpl"}
    state = executor.push_run(workdir, RUN_ID, client=fake)
    sources = fake.kernels[state.kernel]["metadata"]["dataset_sources"]
    assert "bob/d2s-model-smpl" in sources and "alice/d2s-model-smpl" not in sources


def test_smpl_dataset_env_overrides_default(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Biến ghi đè tên mặc định, ví dụ dataset tài khoản khác chia sẻ."""
    monkeypatch.setenv("D2S_KAGGLE_SMPL_DATASET", "carol/smpl-model")
    workdir, fake = setup
    fake.user_datasets = {"alice/d2s-model-smpl", "carol/smpl-model"}
    state = executor.push_run(workdir, RUN_ID, client=fake)
    sources = fake.kernels[state.kernel]["metadata"]["dataset_sources"]
    assert "carol/smpl-model" in sources and "alice/d2s-model-smpl" not in sources


@pytest.mark.parametrize("override", ["", "carol/missing"])
def test_smpl_dataset_missing_refused_before_push(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    """Tài khoản không thấy dataset SMPL: báo trên máy, không đẩy notebook sẽ lỗi trên Kaggle."""
    monkeypatch.setenv("D2S_KAGGLE_SMPL_DATASET", override)
    workdir, fake = setup
    fake.user_datasets = set()
    expected = override or "alice/d2s-model-smpl"
    with pytest.raises(KaggleError, match=f"không thấy dataset {expected}"):
        executor.push_run(workdir, RUN_ID, client=fake)
    assert fake.kernels == {}


def test_notebook_probes_base_torch_without_importing_it_in_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notebook = json.loads(executor.build_notebook({}, "c0ffee", "https://x/r.git", "drive2sim"))
    cell = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code")
    source = "".join(cell["source"])
    commands: list[list[str]] = []

    def run_probe(command: list[str], check: bool) -> subprocess.CompletedProcess[str]:
        assert check
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    def guarded_import(
        name: str,
        global_names: Optional[dict] = None,
        local_names: Optional[dict] = None,
        fromlist: Optional[tuple[str, ...]] = (),
        level: int = 0,
    ) -> object:
        if name == "torch":
            raise AssertionError("The notebook kernel must not retain the base Torch runtime")
        return builtins.__import__(name, global_names, local_names, fromlist, level)

    monkeypatch.setattr(subprocess, "run", run_probe)
    namespace = {"__builtins__": {**vars(builtins), "__import__": guarded_import}}
    # IPython chạy dòng bắt đầu bằng ! riêng; chỉ kiểm tra phần Python của cell.
    python_source = "\n".join(line for line in source.splitlines() if not line.startswith("!"))
    exec(compile(python_source, "kaggle-environment-probe", "exec"), namespace)
    assert commands[0][0] == "nvidia-smi"
    assert commands[1][:2] == [sys.executable, "-c"]
    assert "import torch" in commands[1][2]


def test_notebook_streams_shell_output_before_process_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notebook = json.loads(executor.build_notebook({}, "c0ffee", "https://x/r.git", "drive2sim"))
    cell = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    release = tmp_path / "release"
    messages: list[str] = []

    def record_output(message: str, **kwargs: object) -> None:
        assert kwargs.get("flush")
        messages.append(message)
        if message.strip() == "READY":
            release.touch()

    namespace = {"print": record_output}
    exec(compile("".join(cell["source"]), "kaggle-shell-helper", "exec"), namespace)
    child = (
        "import pathlib,time,sys\n"
        f"release=pathlib.Path({str(release)!r})\n"
        "print('READY',flush=True)\n"
        "deadline=time.monotonic()+5\n"
        "while not release.exists() and time.monotonic()<deadline: time.sleep(0.01)\n"
        "assert release.exists(), 'output was buffered until process exit'\n"
        "print('DONE',flush=True)\n"
    )
    namespace["_run_shell"](f"{shlex.quote(sys.executable)} -u -c {shlex.quote(child)}")
    assert [line.strip() for line in messages] == ["READY", "DONE"]
    with pytest.raises(subprocess.CalledProcessError) as error:
        namespace["_run_shell"]("printf 'FAILED\\n'; exit 7")
    assert error.value.returncode == 7
    assert messages[-1].strip() == "FAILED"
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "kaggle-generated-cell", "exec")


def test_push_materialize_pull_and_resume(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("D2S_KAGGLE_SMPL_DATASET", "alice/smpl-model")
    workdir, fake = setup
    state = executor.push_run(workdir, RUN_ID, client=fake)
    assert state.attempt == 1 and state.kernel.startswith("alice/d2s-")
    assert list(fake.datasets.values()) == [["dataset-metadata.json", SCENE]]
    pushed = fake.kernels[state.kernel]
    assert pushed["metadata"]["dataset_sources"] == [state.dataset, "alice/smpl-model"]
    assert pushed["metadata"]["kernel_sources"] == []
    assert pushed["metadata"]["enable_gpu"] and pushed["metadata"]["is_private"]
    assert pushed["metadata"]["machine_shape"] == "NvidiaTeslaT4"
    text = json.dumps(pushed["notebook"])
    assert "git checkout --quiet c0ffee" in text and "https://x/r.git" in text
    # mọi chỗ giữ chỗ của template đã được điền ($rc, $(nvidia-smi ...) là của bash, giữ nguyên)
    for name in ("run_ids", "commit", "repo_url", "branch", "bundles_json"):
        assert f"${name}" not in text and f"${{{name}}}" not in text
    assert notebook_bundle(fake, state.kernel)["scene_ref.json"]["kaggle_dataset"] == state.dataset
    assert not (workdir.root / ".kaggle" / "upload").exists() or not any(
        (workdir.root / ".kaggle" / "upload").iterdir()
    )

    remote_run = fake_kaggle_run(fake, state.kernel, "failed", None)
    working = remote_run.parents[3]
    scene_link = working / "data" / SCENE / "images"
    assert scene_link.is_symlink() and (working / "data" / SCENE / "splits").is_dir()
    assert not (working / "data" / SCENE / "splits").is_symlink()

    record = executor.pull_run(workdir, RUN_ID, client=fake)
    assert record.status == "failed"
    run_dir = workdir.find_run(RUN_ID)
    assert executor.load_state(run_dir).pulled_utc is not None
    assert (workdir.cache_dir / SCENE / CACHE_KEY / "artifact.json").is_file()

    fake.status = "running"
    with pytest.raises(KaggleError, match="còn đang running"):
        executor.push_run(workdir, RUN_ID, client=fake)
    fake.status = "complete"
    second = executor.push_run(workdir, RUN_ID, client=fake)
    assert second.attempt == 2 and second.kernel.endswith("-2")
    assert fake.kernels[second.kernel]["metadata"]["kernel_sources"] == [state.kernel]
    assert len(fake.datasets) == 1  # cảnh không upload lại

    resumed = fake_kaggle_run(fake, second.kernel, "succeeded", state.kernel)
    assert files.load(resumed / D2S_DIR / RUN_FILE, RunRecord).status == "succeeded"
    assert (resumed.parents[3] / "cache" / SCENE / CACHE_KEY).is_dir()
    # Giữa hai lần tải, run được xuất thêm trên máy: stage này không có trên Kaggle, tải lần nữa
    # không được xoá nó.
    local_d2s = run_dir / D2S_DIR
    local_record = files.load(local_d2s / RUN_FILE, RunRecord)
    extra = local_record.stages[-1].model_copy(update={"stage_id": "export.preview"})
    local_record.stages.append(extra)
    files.dump(local_record, local_d2s / RUN_FILE)
    (local_d2s / "stages" / "export.preview").mkdir(parents=True)
    (local_d2s / "stages" / "export.preview" / "preview.json").write_text("{}")
    pulled = executor.pull_run(workdir, RUN_ID, client=fake)
    assert pulled.status == "succeeded"
    assert pulled.stages[-1].stage_id == "export.preview"
    assert (local_d2s / "stages" / "export.preview" / "preview.json").is_file()
    with pytest.raises(KaggleError, match="đã xong"):
        executor.push_run(workdir, RUN_ID, client=fake)


def test_pull_without_push_and_cli_errors(
    setup: tuple[Workdir, FakeKaggle], capsys: pytest.CaptureFixture
) -> None:
    workdir, fake = setup
    with pytest.raises(KaggleError, match="chưa đẩy"):
        executor.pull_run(workdir, RUN_ID, client=fake)
    code = main(["kaggle", "status", RUN_ID, "--workdir", str(workdir.root), "--json"])
    assert code == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "kaggle_failed"


def test_client_parses_cli_output(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    class Done:
        def __init__(self, code: int, out: str, err: str = "") -> None:
            self.returncode, self.stdout, self.stderr = code, out, err

    def runner(command: list[str]) -> Done:
        calls.append(command)
        if command[1:3] == ["kernels", "status"]:
            return Done(0, 'alice/d2s-1 has status "KernelWorkerStatus.RUNNING"\n')
        if command[1:3] == ["config", "view"]:
            return Done(0, "Configuration values from x\n- username: None\n")
        if command[1:3] == ["datasets", "status"]:
            return Done(1, "", "404 Not Found")
        return Done(1, "", "401 Unauthorized")

    client = KaggleClient(runner=runner, config_dir=tmp_path)  # type: ignore[arg-type]
    pushed = KaggleClient(
        runner=lambda command: Done(
            0, "Kernel version 1 successfully pushed.  Please check progress"
        ),
        config_dir=tmp_path,
    )  # type: ignore[arg-type]
    pushed.push_kernel(tmp_path)
    # thoát 0 mà không báo đã đẩy: Kaggle không tạo notebook
    silent = KaggleClient(
        runner=lambda command: Done(0, "Kernel push error: Notebook not found"),
        config_dir=tmp_path,
    )  # type: ignore[arg-type]
    with pytest.raises(KaggleError, match="Kernel push error"):
        silent.push_kernel(tmp_path)
    assert client.kernel_status("alice/d2s-1") == "running"
    assert not client.dataset_exists("alice/d2s-x")
    with pytest.raises(KaggleError, match="401"):
        client.push_kernel(tmp_path)
    with pytest.raises(KaggleError, match="khoá API"):
        client.username()
    # Tài khoản lấy từ kaggle config view: CLI tự bỏ token sai, nên chỉ lệnh này biết đang dùng gì.
    legacy = KaggleClient(
        runner=lambda command: Done(0, "- username: bob\n- auth_method: LEGACY_API_KEY\n"),
        config_dir=tmp_path,
    )  # type: ignore[arg-type]
    assert legacy.login() == ("bob", "kaggle.json") and legacy.username() == "bob"


def test_resume_picks_newest_attempt_that_has_the_run(tmp_path: Path) -> None:
    """Lần đẩy gần nhất lỗi trước khi ghi output: chạy tiếp từ lần cũ hơn còn kết quả."""
    from types import SimpleNamespace

    from drive2sim.kaggle.bundle import _find_previous_run

    record = SimpleNamespace(
        scene_id=SCENE, run_id=RUN_ID, approach=SimpleNamespace(approach_id="omnire")
    )
    for attempt in (1, 2):
        run = tmp_path / f"d2s-abc-{attempt}" / "runs" / SCENE / "omnire" / RUN_ID / D2S_DIR
        run.mkdir(parents=True)
        (run / RUN_FILE).write_text("{}")
    (tmp_path / "d2s-abc-3").mkdir()  # lần 3 lỗi lúc cài, output trống
    kernels = ["alice/d2s-abc-3", "alice/d2s-abc-2", "alice/d2s-abc-1"]
    found = _find_previous_run(tmp_path, record, kernels)  # type: ignore[arg-type]
    assert found is not None and found.relative_to(tmp_path).parts[0] == "d2s-abc-2"


def test_resume_finds_attempts_mounted_under_notebooks(tmp_path: Path) -> None:
    """Kaggle gắn output ở input/notebooks/<user>/<tên>/ (đo 28/11/2026): vẫn chọn lần mới nhất.

    Trước đây chỉ xét thành phần đầu (luôn là ``notebooks``) nên mọi lần đẩy hoà nhau và lần cũ
    nhất theo tên (chưa có checkpoint) được chọn: train XSIM chạy lại từ bước 1.
    """
    from types import SimpleNamespace

    from drive2sim.kaggle.bundle import _find_previous_run

    record = SimpleNamespace(
        scene_id=SCENE, run_id=RUN_ID, approach=SimpleNamespace(approach_id="omnire")
    )
    for attempt in (5, 7):
        base = tmp_path / "notebooks" / "alice" / f"seq-xsim-64ad-{attempt}"
        run = base / "runs" / SCENE / "omnire" / RUN_ID / D2S_DIR
        run.mkdir(parents=True)
        (run / RUN_FILE).write_text("{}")
    kernels = ["alice/seq-xsim-64ad-7", "alice/seq-xsim-64ad-5"]
    found = _find_previous_run(tmp_path, record, kernels)  # type: ignore[arg-type]
    assert found is not None and "seq-xsim-64ad-7" in found.parts


def test_skip_local_cache_pattern(tmp_path: Path) -> None:
    workdir = Workdir(tmp_path)
    pattern = executor.skip_local_cache(workdir)  # chưa có cache: vẫn bỏ wheel đã build
    assert not re.search(pattern, "wheels/0123abcd/gsplat-1.5.3-cp310-linux_x86_64.whl")
    assert re.search(pattern, f"cache/{SCENE}/prep.masks@0.1.0-ab12/sky/000.png")
    (workdir.cache_dir / SCENE / "prep.masks@0.1.0-ab12").mkdir(parents=True)
    pattern = executor.skip_local_cache(workdir)
    assert not re.search(pattern, f"cache/{SCENE}/prep.masks@0.1.0-ab12/sky/000.png")
    assert not re.search(pattern, f"work/cache/{SCENE}/prep.masks@0.1.0-ab12/a.png")
    assert re.search(pattern, f"cache/{SCENE}/prep.masks@0.1.0-cd34/sky/000.png")
    assert re.search(pattern, f"runs/{SCENE}/omnire/{RUN_ID}/d2s/run.json")


def test_pull_does_not_copy_process_files(tmp_path: Path) -> None:
    """Pid và cancel của phiên Kaggle không được chép về: run sẽ bị coi là đang chạy mãi."""
    local, remote = tmp_path / "local", tmp_path / "remote"
    local.mkdir()
    remote.mkdir()
    for name in ("pid", "cancel", "log.txt"):
        (remote / name).write_text("42 kaggle-host\n")
    executor._merge_d2s(local, remote)
    assert (local / "log.txt").is_file()
    assert not (local / "pid").exists() and not (local / "cancel").exists()


def test_code_source_requires_commit_on_the_cloned_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    """Commit chỉ có trên remote khác (ví dụ fork) thì notebook không checkout được."""
    url = "https://github.com/team/repo.git"
    answers = {
        ("rev-parse", "HEAD"): "abc1234def",
        ("remote", "get-url", "origin"): url,
        ("remote", "-v"): f"fork\thttps://github.com/me/repo.git (fetch)\norigin\t{url} (fetch)",
        ("rev-parse", "--verify", "--quiet", "refs/remotes/origin/drive2sim"): "abc",
        ("branch", "-r", "--contains", "abc1234def", "--list", "origin/*"): "",
    }
    monkeypatch.delenv("D2S_KAGGLE_REPO", raising=False)
    monkeypatch.setattr(executor, "_git", lambda *args: answers.get(args, ""))
    with pytest.raises(KaggleError, match="chưa có trên remote origin"):
        executor.code_source("drive2sim")
    answers[("branch", "-r", "--contains", "abc1234def", "--list", "origin/*")] = (
        "origin/drive2sim"
    )
    assert executor.code_source("drive2sim") == ("abc1234def", url)
    with pytest.raises(KaggleError, match="không có nhánh main"):
        executor.code_source("main")


def test_wait_dataset_ready_polls_until_ready() -> None:
    states = iter(["pending", "pending", "ready"])
    client = FakeKaggle.__new__(FakeKaggle)
    client.dataset_status = lambda slug: next(states)  # type: ignore[method-assign]
    sleeps: list[float] = []
    executor.wait_dataset_ready(client, "alice/d2s-x", sleep=sleeps.append)
    assert len(sleeps) == 2
    client.dataset_status = lambda slug: "pending"  # type: ignore[method-assign]
    with pytest.raises(KaggleError, match="vẫn đang xử lý"):
        executor.wait_dataset_ready(client, "alice/d2s-x", timeout_s=20, sleep=lambda s: None)


def test_wait_dataset_ready_retries_while_new_dataset_is_not_visible() -> None:
    """Kaggle trả 403 cho dataset vừa tạo trong vài giây đầu; vẫn chờ tới khi ready."""
    answers = iter([KaggleError("403 Forbidden"), "pending", "ready"])
    client = FakeKaggle.__new__(FakeKaggle)

    def status(slug: str) -> str:
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    client.dataset_status = status  # type: ignore[method-assign]
    sleeps: list[float] = []
    executor.wait_dataset_ready(client, "alice/d2s-x", sleep=sleeps.append)
    assert len(sleeps) == 2

    def forbidden(slug: str) -> str:
        raise KaggleError("403 Forbidden")

    client.dataset_status = forbidden  # type: ignore[method-assign]
    with pytest.raises(KaggleError, match="403"):
        executor.wait_dataset_ready(client, "alice/d2s-x", timeout_s=20, sleep=lambda s: None)


def test_kernel_state_survives_cli_failure(setup: tuple[Workdir, FakeKaggle]) -> None:
    """Không hỏi được Kaggle vẫn trả thông tin đã lưu, để Studio còn hiện và cho tải về."""
    workdir, fake = setup
    run_dir = workdir.find_run(RUN_ID)
    state = {
        "username": "alice", "kernel": "alice/d2s-x-1", "attempt": 1, "dataset": "alice/d",
        "commit": "abc", "pushed_utc": "2026-11-13T10:00:00+00:00", "pulled_utc": None,
    }  # fmt: skip
    (run_dir / D2S_DIR / "kaggle.json").write_text(json.dumps(state))

    def broken(slug: str) -> str:
        raise KaggleError("401 Unauthorized")

    fake.kernel_status = broken  # type: ignore[method-assign]
    result = executor.kernel_state(workdir, RUN_ID, client=fake)
    assert result["kernel"] == "alice/d2s-x-1" and result["status"] is None
    assert "401" in result["status_error"]


def test_other_account_is_named(setup: tuple[Workdir, FakeKaggle]) -> None:
    """Run đẩy bằng tài khoản khác: báo rõ cần đổi lại khoá nào, không chạy tiếp, không tải."""
    workdir, fake = setup
    run_dir = workdir.find_run(RUN_ID)
    state = {
        "username": "alice", "kernel": "alice/d2s-x-1", "attempt": 1, "dataset": "alice/d",
        "commit": "abc", "pushed_utc": "2026-11-13T10:00:00+00:00", "pulled_utc": None,
    }  # fmt: skip
    (run_dir / D2S_DIR / "kaggle.json").write_text(json.dumps(state))

    def forbidden(slug: str) -> str:
        raise KaggleError("403 Forbidden")

    fake.kernel_status = forbidden  # type: ignore[method-assign]
    fake.user = "bob"
    result = executor.kernel_state(workdir, RUN_ID, client=fake)
    assert "alice" in result["status_error"] and "bob" in result["status_error"]
    with pytest.raises(KaggleError, match="đổi lại khoá API của alice"):
        executor.pull_run(workdir, RUN_ID, client=fake)
    fake.kernel_status = lambda slug: "error"  # type: ignore[method-assign]
    with pytest.raises(KaggleError, match="không đọc được notebook cũ"):
        executor.push_run(workdir, RUN_ID, client=fake)


def test_client_retries_rate_limited_calls(tmp_path: Path) -> None:
    replies = [(1, "", "429 Client Error: Too Many Requests"), (0, "ok\n", "")]
    waits: list[float] = []

    def runner(command: list[str]) -> subprocess.CompletedProcess:
        code, out, err = replies.pop(0)
        return subprocess.CompletedProcess(command, code, out, err)

    client = KaggleClient(runner=runner, config_dir=tmp_path, sleep=waits.append)
    assert client._call("kernels", "status", "x") == "ok\n"
    assert waits == [60]
    always = KaggleClient(
        runner=lambda c: subprocess.CompletedProcess(c, 1, "", "429 Too Many Requests"),
        config_dir=tmp_path,
        sleep=waits.append,
    )
    with pytest.raises(KaggleError, match="429"):
        always._call("kernels", "status", "x")
    assert waits == [60, 60, 180, 600]


def test_pull_light_reads_small_files_from_log(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64

    monkeypatch.setenv("D2S_KAGGLE_SMPL_DATASET", "alice/smpl-model")
    workdir, fake = setup
    state = executor.push_run(workdir, RUN_ID, client=fake)
    run_rel = workdir.find_run(RUN_ID).relative_to(workdir.root).as_posix()
    record = files.load(workdir.find_run(RUN_ID) / D2S_DIR / RUN_FILE, RunRecord)
    record.status = "succeeded"
    summary = {"overall": {"psnr": 25.0}}
    light = {
        f"{run_rel}/d2s/run.json": record.model_dump_json(),
        f"{run_rel}/d2s/stages/eval.standard/summary.json": json.dumps(summary),
    }
    encoded = base64.b64encode(json.dumps(light).encode()).decode()
    fake.kernel_logs = lambda slug: f"...\n{executor.RUN_LIGHT_MARKER} {encoded}\n"  # type: ignore
    pulled = executor.pull_run_light(workdir, RUN_ID, client=fake)
    run_dir = workdir.find_run(RUN_ID)
    assert pulled.status == "succeeded"
    stage = run_dir / D2S_DIR / "stages" / "eval.standard" / "summary.json"
    assert json.loads(stage.read_text()) == summary
    assert executor.load_state(run_dir).pulled_utc is None  # vẫn cần tải đủ sau
    assert executor.load_state(run_dir).kernel == state.kernel

    fake.kernel_logs = lambda slug: "log cũ không có kết quả"  # type: ignore
    with pytest.raises(KaggleError, match="không có kết quả nhỏ"):
        executor.pull_run_light(workdir, RUN_ID, client=fake)


def test_remote_status_for_studio(tmp_path: Path) -> None:
    from drive2sim.studio.api.routes.runs import _remote

    workdir = make_workdir(tmp_path)
    run_dir = workdir.find_run(RUN_ID)
    record = files.load(run_dir / D2S_DIR / RUN_FILE, RunRecord)
    assert _remote(workdir, record) == {"pushed": False, "status": None, "checked_utc": None}
    state = {"username": "u", "kernel": "u/k-1", "attempt": 1, "dataset": "u/d", "commit": "c"}
    (run_dir / D2S_DIR / executor.STATE_FILE).write_text(
        json.dumps({**state, "pushed_utc": "2026-11-15T00:00:00+00:00"})
    )
    executor.record_status(run_dir, "u/k-0", "complete")  # notebook cũ: bỏ qua
    assert _remote(workdir, record)["status"] is None
    executor.record_status(run_dir, "u/k-1", "running")
    remote = _remote(workdir, record)
    assert remote["pushed"] and remote["status"] == "running" and remote["checked_utc"]
    assert _remote(workdir, record.model_copy(update={"status": "succeeded"})) is None
    # Lần 1 lỗi đã tải về, rồi đẩy lại: trên máy vẫn "failed" nhưng phải hiện trạng thái lần 2.
    failed = record.model_copy(update={"status": "failed"})
    assert _remote(workdir, failed)["status"] == "running"
    state_path = run_dir / D2S_DIR / executor.STATE_FILE
    pulled = {**json.loads(state_path.read_text()), "pulled_utc": "2026-11-15T01:00:00+00:00"}
    state_path.write_text(json.dumps(pulled))
    assert _remote(workdir, failed) is None  # đã tải kết quả lần đẩy mới nhất


def add_other_run(workdir: Workdir, run_id: str, username: str, params: dict, kernel: str) -> None:
    """Một run Kaggle khác cùng cảnh đã tải về, có ``prep.smpl`` xong với khoá cache."""
    run_dir = workdir.run_dir(SCENE, "omnire", run_id)
    record = files.load(workdir.find_run(RUN_ID) / D2S_DIR / RUN_FILE, RunRecord)
    record = record.model_copy(update={"run_id": run_id, "status": "succeeded"})
    record.stages = [
        record.stages[0].model_copy(
            update={"status": "succeeded", "params": params, "cache_key": f"{SCENE}/{CACHE_KEY}"}
        )
    ]
    files.dump(record, run_dir / D2S_DIR / RUN_FILE)
    state = executor.KaggleState(username, kernel, 1, "ds", "c0ffee", "t", kernels=[kernel])
    (run_dir / D2S_DIR / executor.STATE_FILE).write_text(json.dumps(state.to_dict()))


def test_push_attaches_notebook_that_has_the_cache(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lần đẩy đầu gắn output của run khác cùng tài khoản đã có SMPL với cùng tham số."""
    monkeypatch.setenv("D2S_KAGGLE_SMPL_DATASET", "alice/smpl-model")
    workdir, fake = setup
    add_other_run(workdir, "20261112-000000-omnire-0001", "alice", {}, "alice/old-1")
    add_other_run(workdir, "20261112-000001-omnire-0002", "alice", {"x": 1}, "alice/params-1")
    add_other_run(workdir, "20261112-000002-omnire-0003", "bob", {}, "bob/other-1")
    add_other_run(workdir, "20261112-000003-omnire-0004", "alice", {}, "alice/gone-1")
    statuses = {"alice/old-1": "complete"}

    def status(slug: str) -> str:
        if slug not in statuses:
            raise KaggleError("404 not found")  # notebook đã xoá
        return statuses[slug]

    monkeypatch.setattr(fake, "kernel_status", status)
    state = executor.push_run(workdir, RUN_ID, client=fake)
    assert fake.kernels[state.kernel]["metadata"]["kernel_sources"] == ["alice/old-1"]

    statuses["alice/old-1"] = "running"  # chưa có output
    assert executor.cache_kernels(fake, workdir, workdir_record(workdir), "alice") == []


def workdir_record(workdir: Workdir) -> RunRecord:
    return files.load(workdir.find_run(RUN_ID) / D2S_DIR / RUN_FILE, RunRecord)


def test_materialize_copies_finished_cache_of_mounted_outputs(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("D2S_KAGGLE_SMPL_DATASET", "alice/smpl-model")
    workdir, fake = setup
    state = executor.push_run(workdir, RUN_ID, client=fake)
    input_root = fake.root / "input"
    done = input_root / "old-1" / "cache" / SCENE / CACHE_KEY
    done.mkdir(parents=True)
    (done / "artifact.json").write_text("{}")
    (done / "sky.png").write_bytes(b"png")
    (input_root / "old-1" / "cache" / SCENE / "prep.masks@0.1.0-ab12").mkdir()  # chưa xong
    bundle_dir = fake.root / "bundle"
    bundle_dir.mkdir()
    for name, content in notebook_bundle(fake, state.kernel).items():
        (bundle_dir / name).write_text(json.dumps(content))
    working = Workdir(fake.root / "working")
    materialize(read_bundle(bundle_dir), working, input_root)
    copied = working.cache_dir / SCENE / CACHE_KEY
    assert (copied / "sky.png").is_file() and not (copied / "sky.png").is_symlink()
    assert not (working.cache_dir / SCENE / "prep.masks@0.1.0-ab12").exists()


def test_status_commands_time_out_quickly(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[float] = []

    def fake_run(command: list[str], timeout: float) -> subprocess.CompletedProcess:
        timeouts.append(timeout)
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(client_module.subprocs, "run", fake_run)
    with pytest.raises(KaggleError, match="5 phút"):
        REAL_RUN_CLI(["kaggle", "datasets", "status", "alice/x"])
    with pytest.raises(KaggleError):
        REAL_RUN_CLI(["kaggle", "kernels", "output", "alice/x"])
    assert timeouts == [client_module.STATUS_TIMEOUT_S, client_module.CLI_TIMEOUT_S]


def test_wheel_kernel_picks_newest_finished_notebook_of_same_account(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nguồn wheel: notebook mới nhất chạy xong (``complete``) của cùng tài khoản.

    Bỏ notebook chưa xong, đã xoá, và notebook lỗi: Kaggle âm thầm bỏ khỏi ``kernel_sources`` mọi
    notebook có lần chạy cuối lỗi (đã thử với notebook thật, 27/11/2026).
    """
    workdir, fake = setup
    for run_id, user, kernel, pushed in (
        ("20261112-000000-omnire-0001", "alice", "alice/old-1", "2026-11-12T00:00:00"),
        ("20261112-000001-omnire-0002", "alice", "alice/running-1", "2026-11-14T00:00:00"),
        ("20261112-000002-omnire-0003", "alice", "alice/gone-1", "2026-11-15T00:00:00"),
        ("20261112-000003-omnire-0004", "bob", "bob/new-1", "2026-11-16T00:00:00"),
        ("20261112-000004-omnire-0005", "alice", "alice/done-1", "2026-11-13T00:00:00"),
    ):
        add_other_run(workdir, run_id, user, {}, kernel)
        state_path = workdir.find_run(run_id) / D2S_DIR / executor.STATE_FILE
        state = {**json.loads(state_path.read_text()), "pushed_utc": pushed}
        state_path.write_text(json.dumps(state))
    statuses = {"alice/old-1": "complete", "alice/running-1": "running", "alice/done-1": "error"}

    def status(slug: str) -> str:
        if slug not in statuses:
            raise KaggleError("404 not found")
        return statuses[slug]

    monkeypatch.setattr(fake, "kernel_status", status)
    assert executor.wheel_kernel(fake, workdir, "alice") == "alice/old-1"
    statuses["alice/done-1"] = "complete"
    assert executor.wheel_kernel(fake, workdir, "alice") == "alice/done-1"
    assert executor.wheel_kernel(fake, workdir, "carol") is None


def test_new_account_gets_local_cache_as_dataset(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tài khoản chưa có notebook nào có SMPL: upload cache trên máy thành dataset, dùng lại."""
    monkeypatch.setenv("D2S_KAGGLE_SMPL_DATASET", "carol/smpl-model")
    workdir, fake = setup
    fake.user = "carol"
    add_other_run(workdir, "20261112-000000-omnire-0001", "alice", {}, "alice/old-1")
    entry = workdir.cache_dir / SCENE / CACHE_KEY
    entry.mkdir(parents=True)
    (entry / "artifact.json").write_text("{}")
    (entry / "smpl.npz").write_bytes(b"x")
    state = executor.push_run(workdir, RUN_ID, client=fake)
    metadata = fake.kernels[state.kernel]["metadata"]
    cache_sets = [d for d in metadata["dataset_sources"] if "/d2s-cache-" in d]
    assert len(cache_sets) == 1 and cache_sets[0].startswith("carol/")
    assert metadata["kernel_sources"] == []  # notebook của alice: tài khoản khác, không đọc được
    uploaded = fake.root / "input" / cache_sets[0].split("/")[1] / "cache" / SCENE / CACHE_KEY
    assert (uploaded / "smpl.npz").is_file()
    # đẩy lần nữa (run khác cùng cảnh): dùng lại dataset, không upload lại
    count = len(fake.datasets)
    assert executor.cache_dataset(fake, workdir, workdir_record(workdir), "carol", {"prep.smpl"})
    assert len(fake.datasets) == count


def test_push_two_runs_share_one_notebook_and_one_pull(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hai run một notebook (mỗi run một GPU): gói riêng, tải một lần ghép cả hai."""
    monkeypatch.setenv("D2S_KAGGLE_SMPL_DATASET", "alice/smpl-model")
    workdir, fake = setup
    second = "20261112-000009-omnire-beef"
    source = workdir.find_run(RUN_ID) / D2S_DIR / RUN_FILE
    record = files.load(source, RunRecord).model_copy(update={"run_id": second})
    files.dump(record, workdir.run_dir(SCENE, "omnire", second) / D2S_DIR / RUN_FILE)

    with pytest.raises(KaggleError, match="NvidiaTeslaT4"):
        executor.push_runs(workdir, [RUN_ID, second], client=fake, accelerator="NvidiaL4")
    with pytest.raises(KaggleError, match="1 tới 2"):
        executor.push_runs(workdir, [RUN_ID, RUN_ID], client=fake)
    states = executor.push_runs(workdir, [RUN_ID, second], client=fake)
    kernel = states[0].kernel
    assert states[1].kernel == kernel and "-pair-" in kernel and kernel.endswith("-beef-1")
    assert len(fake.kernels) == 1
    metadata = fake.kernels[kernel]["metadata"]
    assert metadata["dataset_sources"].count("alice/smpl-model") == 1  # không gắn trùng
    bundles = notebook_bundles(fake, kernel)
    assert set(bundles) == {RUN_ID, second}

    # notebook chạy: hai run ghi vào cùng thư mục làm việc
    input_root = fake.root / "input"
    working = Workdir(fake.root / "working" / "pair")
    for run_id, bundle in bundles.items():
        bundle_dir = fake.root / "bundle" / run_id
        bundle_dir.mkdir(parents=True)
        for name, content in bundle.items():
            (bundle_dir / name).write_text(json.dumps(content))
        run_dir = materialize(read_bundle(bundle_dir), working, input_root)
        done = files.load(run_dir / D2S_DIR / RUN_FILE, RunRecord)
        done.status = "succeeded"
        files.dump(done, run_dir / D2S_DIR / RUN_FILE)
    output = fake.root / "output" / kernel.split("/")[1]
    shutil.copytree(working.root / "runs", output / "runs")

    calls = []
    original = fake.kernel_output
    monkeypatch.setattr(fake, "kernel_output", lambda *a: calls.append(a) or original(*a))
    pack_pattern = packing.pack_file_pattern(workdir.cache_dir)
    assert executor.pull_run(workdir, RUN_ID, client=fake).status == "succeeded"
    # Một lần thử gói d2s-pack/ (notebook này không có), rồi một lần tải file rời cho cả hai run.
    assert [call[2] == pack_pattern for call in calls] == [True, False]
    other = files.load(workdir.find_run(second) / D2S_DIR / RUN_FILE, RunRecord)
    assert other.status == "succeeded"
    assert executor.load_state(workdir.find_run(second)).pulled_utc is not None


def test_rerun_resets_stage_only_after_copying_previous_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--rerun eval.standard: stage được đặt lại một lần, ngay sau khi chép run của lần trước."""
    from drive2sim.kaggle import bundle as bundle_module

    scene = tmp_path / "input" / "scene"
    scene.mkdir(parents=True)
    previous = tmp_path / "input" / "d2s-x-1" / "runs" / SCENE / "omnire" / RUN_ID
    (previous / D2S_DIR).mkdir(parents=True)
    record = {"run_id": RUN_ID, "scene_id": SCENE, "split_id": "s", "approach": {}}
    reset: list[str] = []
    monkeypatch.setattr(bundle_module, "_find_scene", lambda root, scene_id: scene)
    monkeypatch.setattr(bundle_module, "_find_previous_run", lambda *a: previous)
    monkeypatch.setattr(
        bundle_module.RunRecord,
        "model_validate",
        lambda data: __import__("types").SimpleNamespace(
            run_id=RUN_ID,
            scene_id=SCENE,
            split_id="s",
            scene_mask_digest=None,
            approach=__import__("types").SimpleNamespace(approach_id="omnire"),
        ),
    )
    monkeypatch.setattr(bundle_module, "reset_stage", lambda run_dir, stage: reset.append(stage))
    (previous / D2S_DIR / RUN_FILE).write_text("{}")
    job = {
        "run.json": record,
        "split.json": {},
        "resume.json": {"kernels": ["alice/d2s-x-1"], "rerun": ["eval.standard"]},
    }
    workdir = Workdir(tmp_path / "working")
    materialize(job, workdir, tmp_path / "input")
    assert reset == ["eval.standard"]
    materialize(job, workdir, tmp_path / "input")  # lần gọi sau (--prepare-only rồi chạy)
    assert reset == ["eval.standard"]


def test_rerun_needs_known_stage_and_previous_push(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("D2S_KAGGLE_SMPL_DATASET", "alice/smpl-model")
    workdir, fake = setup
    record = files.load(workdir.find_run(RUN_ID) / D2S_DIR / RUN_FILE, RunRecord)
    with pytest.raises(KaggleError, match="chưa đẩy lần nào"):
        executor.push_runs(workdir, [RUN_ID], client=fake, rerun=[record.stages[-1].stage_id])
    with pytest.raises(KaggleError, match="không có stage"):
        executor.push_runs(workdir, [RUN_ID], client=fake, rerun=["nope.stage"])


def test_pull_downloads_packs_instead_of_loose_files(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("D2S_KAGGLE_SMPL_DATASET", "alice/smpl-model")
    workdir, fake = setup
    state = executor.push_run(workdir, RUN_ID, client=fake)
    fake_kaggle_run(fake, state.kernel, "succeeded", None, pack=True)
    output = fake.root / "output" / state.kernel.split("/")[1]
    assert (output / packing.PACK_DIR / packing.RUNS_ARCHIVE).is_file()
    assert (output / packing.PACK_DIR / "cache" / SCENE / f"{CACHE_KEY}.tar").is_file()
    assert (output / "cache" / SCENE / CACHE_KEY).is_dir()  # file rời giữ cho notebook sau
    downloaded: list[str] = []
    original = fake.kernel_output

    def spy(slug: str, destination: Path, file_pattern: Optional[str] = None) -> None:
        before = set(destination.rglob("*")) if destination.exists() else set()
        original(slug, destination, file_pattern)
        downloaded.extend(p.name for p in set(destination.rglob("*")) - before if p.is_file())

    monkeypatch.setattr(fake, "kernel_output", spy)
    record = executor.pull_run(workdir, RUN_ID, client=fake)
    assert record.status == "succeeded"
    assert downloaded and all(name.endswith(".tar") for name in downloaded)  # chỉ tải gói
    assert (workdir.cache_dir / SCENE / CACHE_KEY / "artifact.json").is_file()
    assert not list(workdir.root.rglob(packing.PACK_DIR))


def test_pack_pattern_skips_local_cache_and_unpack_rejects_escape(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    (cache / "s1" / "a@1").mkdir(parents=True)
    pattern = packing.pack_file_pattern(cache)
    assert re.search(pattern, "d2s-pack/runs.tar")
    assert re.search(pattern, "d2s-pack/cache/s1/b@2.tar")
    assert not re.search(pattern, "d2s-pack/cache/s1/a@1.tar")  # máy đã có mục này
    assert not re.search(pattern, "cache/s1/b@2/sky_masks/0_0.png")  # file rời không tải
    assert re.search(packing.pack_file_pattern(tmp_path / "none"), "d2s-pack/runs.tar")

    bad = tmp_path / "out" / packing.PACK_DIR / packing.RUNS_ARCHIVE
    bad.parent.mkdir(parents=True)
    with tarfile.open(bad, "w") as archive:
        info = tarfile.TarInfo("../evil")
        info.size = 1
        archive.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="ra ngoài"):
        packing.unpack_output(tmp_path / "out")
    assert not (tmp_path / "evil").exists()


def test_notebook_completes_when_the_run_fails() -> None:
    """Run lỗi không làm notebook kết thúc ``error``.

    Kaggle âm thầm bỏ khỏi ``kernel_sources`` notebook có lần chạy cuối lỗi, nên lần đẩy sau
    không chạy tiếp được từ output đó (đã thử với notebook thật, 27/11/2026). Ô cuối chỉ in
    cảnh báo.
    """
    notebook = json.loads(executor.build_notebook({RUN_ID: {}}, "c0ffee", "https://x/r.git", "b"))
    last = "".join(notebook["cells"][-1]["source"])
    assert "run_exit_code" in last and "D2S_RUN_LIGHT" in last
    assert "SystemExit" not in last and "raise" not in last


def test_pull_keeps_a_push_made_while_downloading(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Đẩy lại trong lúc Studio đang tải output lần trước: tải xong không xoá lần đẩy mới.

    Đã gặp thật: ``pull_run`` ghi lại ``kaggle.json`` đọc lúc bắt đầu tải, làm số lần đẩy lùi lại
    và đánh dấu đã tải, nên Studio thôi theo dõi notebook mới.
    """
    monkeypatch.setenv("D2S_KAGGLE_SMPL_DATASET", "alice/smpl-model")
    workdir, fake = setup
    first = executor.push_run(workdir, RUN_ID, client=fake)
    fake_kaggle_run(fake, first.kernel, "failed", None)
    download = fake.kernel_output
    pushed: list[executor.KaggleState] = []

    def push_while_downloading(
        slug: str, destination: Path, file_pattern: Optional[str] = None
    ) -> None:
        download(slug, destination, file_pattern)
        if not pushed:
            pushed.append(executor.push_run(workdir, RUN_ID, client=fake))

    monkeypatch.setattr(fake, "kernel_output", push_while_downloading)
    executor.pull_run(workdir, RUN_ID, client=fake)
    state = executor.load_state(workdir.find_run(RUN_ID))
    assert state.attempt == 2 and state.kernel == pushed[0].kernel
    assert state.kernels == [first.kernel, pushed[0].kernel]
    assert state.pulled_utc is None  # lần đẩy mới chưa được tải


def _cell_sources(notebook: dict) -> str:
    return "\n".join("".join(cell["source"]) for cell in notebook["cells"])


def test_notebook_runs_pytest_only_when_asked() -> None:
    """``--pytest`` thêm lần chạy pytest trên GPU (như ``make test-gpu``) sau run, không dừng run.

    Log đầy đủ ghi vào ``d2s/pytest_gpu.log`` của từng run và nằm trong kết quả nhỏ của log, nên
    ``d2s kaggle pull --light`` mang về được.
    """
    default = json.loads(executor.build_notebook({RUN_ID: {}}, "c0ffee", "https://x/r.git", "b"))
    asked = json.loads(
        executor.build_notebook({RUN_ID: {}}, "c0ffee", "https://x/r.git", "b", pytest=True)
    )
    assert 'if [ "0" != "1" ]' in _cell_sources(default)
    assert 'if [ "1" != "1" ]' in _cell_sources(asked)
    assert "-m pytest" in _cell_sources(asked)
    assert '"pytest_gpu.log"' in "".join(asked["cells"][-1]["source"])  # mẫu file kết quả nhỏ


def test_push_passes_pytest_flag_to_notebook(
    setup: tuple[Workdir, FakeKaggle], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("D2S_KAGGLE_SMPL_DATASET", "alice/smpl-model")
    workdir, fake = setup
    state = executor.push_runs(workdir, [RUN_ID], client=fake, pytest=True)[0]
    assert 'if [ "1" != "1" ]' in _cell_sources(fake.kernels[state.kernel]["notebook"])
