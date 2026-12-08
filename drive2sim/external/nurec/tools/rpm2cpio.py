#!/usr/bin/env python3
"""rpm2cpio tối giản: bỏ lead và hai header của gói RPM, giải nén payload ra cpio (stdout).

``install-unprivileged.sh`` của Apptainer giải nén gói RPM bằng ``rpm2cpio``; máy Ubuntu thường
không có lệnh này và cài cần root. ``envs/install_nurec_full.sh`` đặt file này vào PATH dưới tên
``rpm2cpio`` khi máy thiếu. Payload nén zstd cần lệnh ``zstd``; xz và gzip dùng thư viện chuẩn.

Dùng: rpm2cpio <gói.rpm> | cpio -idm
"""

import gzip
import lzma
import struct
import subprocess
import sys

LEAD_SIZE = 96
HEADER_MAGIC = b"\x8e\xad\xe8"


def main():
    """Đọc RPM từ file hoặc stdin, ghi payload đã giải nén ra stdout."""
    source = sys.stdin.buffer if len(sys.argv) < 2 or sys.argv[1] == "-" else open(sys.argv[1], "rb")
    data = source.read()
    pos = LEAD_SIZE
    for index in range(2):  # header chữ ký, header chính
        if data[pos : pos + 3] != HEADER_MAGIC:
            sys.exit("không phải header RPM")
        entries, size = struct.unpack(">II", data[pos + 8 : pos + 16])
        pos += 16 + entries * 16 + size
        if index == 0:
            pos = (pos + 7) & ~7  # header chữ ký căn 8 byte
    payload = data[pos:]
    out = sys.stdout.buffer
    if payload[:4] == b"\x28\xb5\x2f\xfd":
        unpacked = subprocess.run(["zstd", "-dc"], input=payload, capture_output=True, check=True)
        out.write(unpacked.stdout)
    elif payload[:6] == b"\xfd7zXZ\x00":
        out.write(lzma.decompress(payload))
    elif payload[:2] == b"\x1f\x8b":
        out.write(gzip.decompress(payload))
    else:
        out.write(payload)


if __name__ == "__main__":
    main()
