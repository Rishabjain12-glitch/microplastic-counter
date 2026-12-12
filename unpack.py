#!/usr/bin/env python3
"""Incrementally extract downloaded MP_*.tar archives with a per-run time cap."""

import os
import sys
import tarfile
import time
from pathlib import Path

DOWNLOADS_DIR = Path.home() / "mnt" / "Downloads"
DEST_DIR = DOWNLOADS_DIR / "New Compressed (zipped) Folder 2"
STAMP_DIR = Path(__file__).resolve().parent / ".extracted"


def is_stable_file(p: Path, wait_sec: float = 1.0) -> bool:
    sz = p.stat().st_size
    time.sleep(wait_sec)
    return p.stat().st_size == sz


def extract_archives(budget_sec: float) -> None:
    STAMP_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    archives = sorted(
        p for p in DOWNLOADS_DIR.iterdir()
        if p.name.startswith("MP_") and p.name.endswith(".tar")
    )

    for tar_path in archives:
        sample_id = tar_path.name[3:-4]
        stamp = STAMP_DIR / sample_id
        if stamp.exists() or not is_stable_file(tar_path):
            continue

        try:
            tf = tarfile.open(tar_path)
            members = tf.getmembers()
        except (tarfile.TarError, OSError):
            continue

        completed = True
        with tf:
            for member in members:
                if not member.isfile():
                    continue
                target = DEST_DIR / member.name
                if target.exists() and target.stat().st_size == member.size:
                    continue
                if time.monotonic() - t0 > budget_sec:
                    completed = False
                    break
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = Path(str(target) + ".part")
                src = tf.extractfile(member)
                if src is not None:
                    tmp.write_bytes(src.read())
                    os.replace(tmp, target)

        if completed:
            stamp.touch()
            print(f"unpacked {sample_id} ({len(members)} files)")
        else:
            print(f"paused {sample_id} (will resume next run)")
            break

    done_ids = sorted(p.name for p in STAMP_DIR.iterdir())
    print("unpacked so far:", " ".join(done_ids))


if __name__ == "__main__":
    limit = float(sys.argv[1]) if len(sys.argv) > 1 else 35.0
    extract_archives(limit)
