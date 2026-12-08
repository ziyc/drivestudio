"""Tải một image OCI công khai từ ghcr.io về thư mục OCI layout, tải tiếp được khi bị ngắt.

Dùng ở bước 2 của ``envs/install_nurec_full.sh`` (nhánh Apptainer): ``apptainer pull docker://...``
lỗi ``PROTOCOL_ERROR`` ở lớp 6,2 GB của ``nurec_dev_deps`` khi kết nối HTTP/2 bị ngắt và phải tải
lại từ đầu (máy lab, 07/12/2026). Script này tải từng blob qua HTTP/1.1, nối tiếp phần đã có bằng
header ``Range``, kiểm SHA-256, rồi ghi ``oci-layout`` và ``index.json`` để
``apptainer build x.sif oci:<thư mục>`` đọc được. Chỉ dùng thư viện chuẩn (chạy bằng ``python3``
của máy).

Dùng: python3 fetch_oci.py ghcr.io/nvidia/nurec/nurec_dev_deps:26.10 <thư mục ra>
"""

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MANIFEST_TYPES = ", ".join(
    [
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
)
CHUNK = 8 * 1024 * 1024
ATTEMPTS = 60


def token(registry, repository):
    """Lấy token đọc ẩn danh của registry cho repository công khai."""
    url = f"https://{registry}/token?scope=repository:{repository}:pull"
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)["token"]


def request(registry, repository, path, headers=None):
    """Mở ``/v2/<repository>/<path>`` kèm token mới (token ghcr.io hết hạn sau vài phút)."""
    url = f"https://{registry}/v2/{repository}/{path}"
    req = urllib.request.Request(url, headers=headers or {})
    req.add_header("Authorization", f"Bearer {token(registry, repository)}")
    return urllib.request.urlopen(req, timeout=120)


def fetch_blob(registry, repository, digest, size, target):
    """Tải một blob vào ``target``, nối tiếp phần đã có; kiểm kích thước và SHA-256."""
    for attempt in range(1, ATTEMPTS + 1):
        have = target.stat().st_size if target.exists() else 0
        if have == size:
            break
        if have > size:
            target.unlink()
            have = 0
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with request(registry, repository, f"blobs/{digest}", headers) as response:
                if have and response.status != 206:
                    have = 0  # server không nhận Range: tải lại từ đầu
                with open(target, "ab" if have else "wb") as out:
                    while True:
                        block = response.read(CHUNK)
                        if not block:
                            break
                        out.write(block)
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            print(f"  {digest[7:19]} lần {attempt}: {error}; tải tiếp sau 5 s", flush=True)
            time.sleep(5)
        print(
            f"  {digest[7:19]} {target.stat().st_size if target.exists() else 0}/{size}",
            flush=True,
        )
    if not target.exists() or target.stat().st_size != size:
        sys.exit(f"không tải đủ {digest} sau {ATTEMPTS} lần")
    sha = hashlib.sha256()
    with open(target, "rb") as data:
        for block in iter(lambda: data.read(CHUNK), b""):
            sha.update(block)
    if "sha256:" + sha.hexdigest() != digest:
        target.unlink()
        sys.exit(f"sai SHA-256 ở {digest}; đã xoá, chạy lại để tải lại")


def main():
    """Đọc tham số, tải manifest và mọi blob, ghi OCI layout."""
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    reference, out = sys.argv[1], Path(sys.argv[2])
    name, tag = reference.rsplit(":", 1)
    registry, repository = name.split("/", 1)
    blobs = out / "blobs" / "sha256"
    blobs.mkdir(parents=True, exist_ok=True)
    with request(registry, repository, f"manifests/{tag}", {"Accept": MANIFEST_TYPES}) as resp:
        raw = resp.read()
    manifest = json.loads(raw)
    manifest_digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    (blobs / manifest_digest[7:]).write_bytes(raw)
    for blob in [manifest["config"], *manifest["layers"]]:
        fetch_blob(registry, repository, blob["digest"], blob["size"], blobs / blob["digest"][7:])
    (out / "oci-layout").write_text(json.dumps({"imageLayoutVersion": "1.0.0"}))
    entry = {
        "mediaType": manifest.get("mediaType", "application/vnd.oci.image.manifest.v1+json"),
        "digest": manifest_digest,
        "size": len(raw),
        "annotations": {"org.opencontainers.image.ref.name": tag},
    }
    (out / "index.json").write_text(json.dumps({"schemaVersion": 2, "manifests": [entry]}))
    print(f"xong: {out}")


if __name__ == "__main__":
    main()
