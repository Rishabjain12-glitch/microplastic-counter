"""Diagnostic spot-check utility for inspecting detector output on sample images.

CLI:
    python review.py pick  <root_dir> [count]
    python review.py one   <image_path>
    python review.py sheet
"""

import csv
import json
import os
import sys
import time

import cv2
import numpy as np

import counting
from detector import find_candidates, mark_radius, paper_area

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = counting.CHECK_FOLDER
LIST_FILE = os.path.join(OUT, "check_list.txt")
MUST_HAVE = [("30.7", "A005")]

GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 220, 255)
MAGENTA = (255, 0, 255)
BLUE = (255, 160, 0)

SKIP_LETTER = {"filter edge": "E", "on band": "B", "paper edge glow": "G"}
DROP_LETTER = {
    "dark centre": "D",
    "dark rim": "R",
    "line round a dark blotch": "L",
    "paper edge step": "S",
}
_JSON_KEYS = (
    "x", "y", "width", "height", "area", "rise", "rise_snr", "speck_snr", "blob_snr",
    "elongation", "solidity", "split_by", "fibre", "line", "skip", "why_skip", "score", "counted",
)


def pick(root, how_many=25):
    root = os.path.abspath(root)
    pool = [
        p for p in counting.list_images(root)
        if os.path.getsize(p) > 100_000 and "Digital Microscope new sample" not in p
    ]
    if not pool:
        print("No eligible images found in", root)
        return

    stride = len(pool) / how_many
    selected = [pool[min(int(i * stride + stride / 2), len(pool) - 1)] for i in range(how_many)]
    for tokens in MUST_HAVE:
        hits = [p for p in pool if all(tok in p for tok in tokens)]
        if hits and hits[0] not in selected:
            selected[len(selected) // 2] = hits[0]

    os.makedirs(OUT, exist_ok=True)
    with open(LIST_FILE, "w", encoding="utf-8") as fh:
        fh.write("\n".join(selected) + "\n")

    print(f"Selected {len(selected)} of {len(pool)} images:")
    for idx, p in enumerate(selected, 1):
        print(f"{idx:02d} {os.path.relpath(p, root)}")


def short_name(path):
    parent = os.path.basename(os.path.dirname(path))
    if parent.lower() in counting.NOT_A_BOTTLE:
        parent = os.path.basename(os.path.dirname(os.path.dirname(path)))
    stem = os.path.basename(path).split(" ")[0].split(".")[0]
    return f"{parent} {stem}"


def brightened(img):
    hi = float(np.percentile(img.max(axis=2), 99.7))
    scale = 255.0 / max(hi, 40.0)
    norm = np.clip(img.astype(np.float32) * scale, 0.0, 255.0) / 255.0
    return (np.power(norm, 0.75) * 255.0).astype(np.uint8)


def label(canvas, txt, x, y, r, color):
    org = (int(x + r * 0.75), int(y - r * 0.75))
    cv2.putText(canvas, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def one(path):
    with open(LIST_FILE, encoding="utf-8") as fh:
        entries = fh.read().splitlines()
    idx = entries.index(path) + 1 if path in entries else 0
    tag = f"{idx:02d} {short_name(path)}"

    t0 = time.monotonic()
    img = cv2.imread(path)
    if img is None:
        print(tag, "unreadable")
        return

    caption = counting.has_caption(path)
    dropped = []
    candidates, bands = find_candidates(img, caption, dropped=dropped)
    active = [c for c in candidates if not c["skip"]]
    bg_type = counting.background_of(img)

    counting.score_candidates(active, bg_type)
    marks = counting.marks_from_scores(active)
    marks.extend(counting.make_mark(b["x"], b["y"], 40, True, band=True) for b in bands)
    total = sum(m["on"] for m in marks)
    elapsed = time.monotonic() - t0

    counting.save_marked_picture(img, marks, os.path.join(OUT, f"{tag} marked.jpg"))

    overlay = brightened(img)
    paper, _ = paper_area(img, caption)
    if paper is not None:
        contours, _ = cv2.findContours(
            (paper * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, BLUE, 1, cv2.LINE_AA)

    for d in dropped:
        pt = (int(d["x"]), int(d["y"]))
        cv2.circle(overlay, pt, int(d["r"]), MAGENTA, 1, cv2.LINE_AA)
        label(overlay, DROP_LETTER.get(d["why"], "?"), d["x"], d["y"], d["r"], MAGENTA)

    for c in candidates:
        if c["skip"]:
            rad = mark_radius(c)
            cv2.circle(overlay, (int(c["x"]), int(c["y"])), rad, YELLOW, 1, cv2.LINE_AA)
            label(overlay, SKIP_LETTER.get(c.get("why_skip"), "?"), c["x"], c["y"], rad, YELLOW)

    for c in active:
        rad = mark_radius(c)
        pt = (int(c["x"]), int(c["y"]))
        if c["counted"]:
            cv2.circle(overlay, pt, rad, GREEN, 1, cv2.LINE_AA)
        elif c["score"] is None or c["score"] >= 0.1:
            cv2.circle(overlay, pt, rad, RED, 1, cv2.LINE_AA)
            txt = "--" if c["score"] is None else str(min(int(c["score"] * 100), 99))
            label(overlay, txt, c["x"], c["y"], rad, RED)

    for b in bands:
        cv2.circle(overlay, (int(b["x"]), int(b["y"])), 40, GREEN, 2, cv2.LINE_AA)
        label(overlay, "band", b["x"], b["y"], 40, GREEN)

    banner = f"{tag}   counted {total}"
    cv2.putText(overlay, banner, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(overlay, banner, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imwrite(os.path.join(OUT, f"{tag} review.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 93])

    rec = {
        "number": idx,
        "name": tag,
        "path": path,
        "background": bg_type,
        "count": total,
        "seconds": round(elapsed, 2),
        "bands": len(bands),
        "paper_edge_seen": paper is not None,
        "kinds": counting.category_counts(marks),
        "candidates": [{k: c.get(k) for k in _JSON_KEYS} for c in candidates],
        "dropped": dropped,
    }
    with open(os.path.join(OUT, f"{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, default=float)
    print(f"{tag}: counted {total} in {elapsed:.1f} s", flush=True)


def sheet():
    records = []
    for fname in sorted(os.listdir(OUT)):
        if fname.endswith(".json"):
            with open(os.path.join(OUT, fname), encoding="utf-8") as fh:
                records.append(json.load(fh))

    cat_cols = list(counting.category_counts([]).keys())
    csv_path = os.path.join(OUT, "check.csv")
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "number", "photo", "count", "seconds", "background", "paper edge seen",
                "found but not counted", "thrown out by a rule", "thrown out as dark",
            ]
            + cat_cols
        )
        for rec in records:
            active = [c for c in rec["candidates"] if not c["skip"]]
            writer.writerow(
                [
                    rec["number"],
                    rec["name"],
                    rec["count"],
                    rec["seconds"],
                    rec["background"],
                    rec["paper_edge_seen"],
                    sum(not c["counted"] for c in active),
                    sum(c["skip"] for c in rec["candidates"]),
                    len(rec["dropped"]),
                ]
                + [rec["kinds"][k] for k in cat_cols]
            )
    print(f"Wrote {len(records)} rows to {csv_path}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pick":
        pick(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 25)
    elif cmd == "one":
        one(sys.argv[2])
    elif cmd == "sheet":
        sheet()
