#!/usr/bin/env python3
"""Fetch full-resolution microscopy images from the shared Google Drive folder."""

import html
import os
import re
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Set the ID of your own shared Google Drive folder, e.g.
#   DRIVE_FOLDER=abc123 python get_photos.py
DRIVE_FOLDER = os.environ.get("DRIVE_FOLDER", "")
HERE = Path(__file__).resolve().parent
TARGET = HERE.parent / "Digital Microscope new sample 1L"

SKIP = (
    {f"{g}.{n}" for g in (30, 40, 70) for n in range(1, 7)}
    | {f"{g}.{n}" for g in (50, 60) for n in range(1, 4)}
    | {f"v.{n}" for n in range(1, 7)}
    | {f"v{n}" for n in range(1, 7)}
)
THUMBNAIL_FOLDERS = {"jpg", "jpeg", "thumbnails"}
WANTED = (".bmp", ".tif", ".tiff", ".png")
PARALLEL = 4
NEEDED_SPACE = 12 * 1024 ** 3

AGENT = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) microplastic-counter"}
ENTRY = re.compile(
    r'<div class="flip-entry" id="entry-([^"]+)".*?<a href="([^"]+)".*?'
    r'<div class="flip-entry-title">(.*?)</div>',
    re.S,
)


def fetch(url, tries=4):
    err = None
    for idx in range(tries):
        try:
            req = urllib.request.Request(url, headers=AGENT)
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read(), resp.headers.get("Content-Type", "")
        except Exception as exc:
            err = exc
            if idx == tries - 1:
                raise
            time.sleep(3 * (idx + 1))
    raise err


def listing(folder_id):
    raw, _ = fetch(f"https://drive.google.com/embeddedfolderview?id={folder_id}")
    text = raw.decode("utf-8", "replace")
    return [
        (fid, html.unescape(title).strip(), "/folders/" in href)
        for fid, href, title in ENTRY.findall(text)
    ]


def plan():
    jobs = []
    samples = []
    for fid, name, is_dir in listing(DRIVE_FOLDER):
        if not is_dir or name in SKIP:
            continue
        samples.append(name)
        pending = [(fid, TARGET / name)]
        while pending:
            cur_id, cur_dir = pending.pop()
            for cid, cname, child_is_dir in listing(cur_id):
                if child_is_dir:
                    if cname.lower() not in THUMBNAIL_FOLDERS:
                        pending.append((cid, cur_dir / cname))
                elif cname.lower().endswith(WANTED):
                    jobs.append((cid, str(cur_dir / cname)))
    return jobs, samples


def already_there(path):
    return os.path.exists(path) and os.path.getsize(path) > 100_000


def download(file_id, path):
    if already_there(path):
        return "had"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    payload, ctype = fetch(url)
    if "text/html" in ctype or len(payload) < 100_000:
        raise RuntimeError("Drive returned an HTML page instead of image data (rate-limited; retry later)")
    tmp_path = path + ".part"
    with open(tmp_path, "wb") as fh:
        fh.write(payload)
    os.replace(tmp_path, path)
    return "new"


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    print("Scanning Drive folder...", flush=True)
    jobs, samples = plan()
    print(f"{len(samples)} sample folders: {', '.join(samples)}", flush=True)
    print(f"{len(jobs)} total images found", flush=True)

    queue = [(fid, p) for fid, p in jobs if not already_there(p)]
    free_bytes = shutil.disk_usage(TARGET).free
    est_bytes = len(queue) * 4_000_000
    print(
        f"{len(jobs) - len(queue)} present, {len(queue)} to fetch "
        f"(~{est_bytes / 1024 ** 3:.1f} GB needed, {free_bytes / 1024 ** 3:.1f} GB free)",
        flush=True,
    )
    if free_bytes < est_bytes + 1024 ** 3:
        print("Insufficient disk space; free up space and retry.", flush=True)
        return 2

    failures = []
    completed = 0
    t0 = time.monotonic()

    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        future_map = {pool.submit(download, fid, p): p for fid, p in queue}
        for fut in as_completed(future_map):
            dest = future_map[fut]
            try:
                fut.result()
            except Exception as exc:
                failures.append(dest)
                print("FAILED", os.path.relpath(dest, TARGET), "-", exc, flush=True)
            completed += 1
            if completed % 25 == 0 or completed == len(queue):
                rate = completed / max(time.monotonic() - t0, 1.0)
                eta_min = (len(queue) - completed) / max(rate, 1e-6) / 60.0
                print(f"{completed}/{len(queue)} fetched (~{eta_min:.0f} min remaining)", flush=True)

    print(f"Done: {len(jobs) - len(failures)}/{len(jobs)} images saved in {TARGET}", flush=True)
    if failures:
        print(f"{len(failures)} failed; re-run to retry.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
