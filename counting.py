"""Single-image and batch microplastic counting, scoring, and categorization."""

import csv
import json
import os
import re
import sys
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import training
from detector import DETECTOR_VERSION, FEATURES, brightness, find_candidates, mark_radius
from training import load_models, to_model_input

IMAGE_TYPES = (".bmp", ".tif", ".tiff", ".png", ".jpg", ".jpeg")
NOT_A_BOTTLE = ("picture", "video", "images", "img", "jpg")
SMALLEST_SIDE = 400
BRIGHT_BACKGROUND = 40
SHOW_FROM = 0.35

CATEGORIES = {
    1: "alone",
    2: "touching or very close",
    3: "overlapping",
    4: "dim one hidden under a bright one",
    5: "small speck",
    6: "dim speck",
    7: "fibre",
}
NOT_SORTED = 0
SMALL_SPECK_AREA = 60
DIM_SPECK_RISE = 15
FIBRE_ELONGATION = 4.0
LINE_FORCE_RISE = 14.0

COLOURS = {
    1: (240, 240, 240),
    2: (255, 220, 0),
    3: (255, 0, 255),
    4: (0, 230, 255),
    5: (120, 255, 120),
    6: (255, 140, 60),
    7: (0, 120, 255),
    NOT_SORTED: (170, 170, 255),
}
BAND_COLOUR = (180, 180, 180)
CIRCLE_COLOUR = (0, 255, 0)

models = None

HERE = os.path.dirname(os.path.abspath(__file__))
MARKED_FOLDER = os.path.join(HERE, "marked pictures")
CHECK_FOLDER = os.path.join(HERE, "check pictures")
OWN_FOLDERS = ("marked pictures", "check pictures", "check pictures before", "__pycache__")
BATCH = 25


def natural_order(text):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def list_images(folder):
    only_filter = {s.strip() for s in os.environ.get("MP_ONLY", "").split(",") if s.strip()}
    root_abs = os.path.abspath(folder)
    found = []

    for dirpath, dirnames, filenames in os.walk(folder):
        if only_filter and os.path.abspath(dirpath) == root_abs:
            dirnames[:] = [d for d in dirnames if d in only_filter]
            filenames = []
        dirnames[:] = [
            d for d in dirnames
            if d not in OWN_FOLDERS and os.path.abspath(os.path.join(dirpath, d)) != HERE
        ]
        for fname in filenames:
            if not fname.startswith(".") and fname.lower().endswith(IMAGE_TYPES):
                found.append(os.path.join(dirpath, fname))

    return sorted(found, key=natural_order)


def folder_of(path, root):
    rel_parts = os.path.relpath(os.path.dirname(path), root).split(os.sep)
    cleaned = [p for p in rel_parts if p not in (".", "") and p.lower() not in NOT_A_BOTTLE]
    return cleaned[0] if cleaned else os.path.basename(os.path.abspath(root))


def bottle_of(folder):
    head = folder.split(".")[0]
    return head if "." in folder and head.isdigit() else folder


def has_caption(path):
    return path.lower().endswith((".tif", ".tiff"))


def background_of(img):
    med = float(np.median(brightness(img)[::8, ::8]))
    return "bright" if med > BRIGHT_BACKGROUND else "dark"


def category_of(cand):
    if cand.get("line") or cand.get("fibre"):
        return 7
    clue = cand.get("split_by", "none")
    if clue == "dip":
        return 2
    if clue == "outline":
        return 3
    if clue == "shelf":
        return 4
    if cand["elongation"] >= FIBRE_ELONGATION:
        return 7
    if cand["rise"] < DIM_SPECK_RISE:
        return 6
    if cand["area"] < SMALL_SPECK_AREA:
        return 5
    return 1


def make_mark(x, y, radius, counted, band=False, candidate=None):
    mk = {
        "x": int(round(x)),
        "y": int(round(y)),
        "r": int(radius),
        "on": bool(counted),
        "band": band,
    }
    if candidate is not None:
        mk["cat"] = category_of(candidate)
        mk["box"] = [
            int(candidate["left"]),
            int(candidate["top"]),
            int(candidate["width"]),
            int(candidate["height"]),
        ]
    return mk


def sort_marks(marks, candidates):
    for mk in marks:
        if mk.get("band") or ("cat" in mk and "box" in mk):
            continue
        nearest = None
        best_dist = None
        for c in candidates:
            dist = np.hypot(c["x"] - mk["x"], c["y"] - mk["y"])
            if dist <= mk["r"] + 8 and (nearest is None or dist < best_dist):
                nearest = c
                best_dist = dist
        if nearest is None:
            mk["cat"] = NOT_SORTED
            rad = mk["r"]
            mk["box"] = [mk["x"] - rad, mk["y"] - rad, 2 * rad, 2 * rad]
        else:
            mk["cat"] = category_of(nearest)
            mk["box"] = [
                int(nearest["left"]),
                int(nearest["top"]),
                int(nearest["width"]),
                int(nearest["height"]),
            ]
    return marks


def category_counts(marks):
    tally = {f"{num} {lbl}": 0 for num, lbl in CATEGORIES.items()}
    tally["not sorted"] = 0
    tally["glowing band"] = 0

    for mk in marks:
        if not mk["on"]:
            continue
        if mk.get("band"):
            tally["glowing band"] += 1
        else:
            cat_id = mk.get("cat", NOT_SORTED)
            if cat_id in CATEGORIES:
                tally[f"{cat_id} {CATEGORIES[cat_id]}"] += 1
            else:
                tally["not sorted"] += 1
    return tally


def draw_marks(img, marks):
    out = img.copy()
    h, w = out.shape[:2]
    stroke = max(2, int(round(2 * max(h, w) / 1280)))
    for mk in marks:
        if mk["on"]:
            cv2.circle(out, (mk["x"], mk["y"]), mk["r"], CIRCLE_COLOUR, stroke, cv2.LINE_AA)
    return out


def save_marked_picture(img, marks, save_to):
    os.makedirs(os.path.dirname(save_to), exist_ok=True)
    cv2.imwrite(save_to, draw_marks(img, marks), [cv2.IMWRITE_JPEG_QUALITY, 92])


def score_candidates(candidates, background):
    global models
    if models is None:
        models = load_models()

    if background in models and candidates:
        bundle = models[background]
        X = to_model_input([[c[f] for f in FEATURES] for c in candidates])
        probs = bundle["model"].predict_proba(X)[:, 1]
        thr = bundle["threshold"]
        for c, prob in zip(candidates, probs):
            c["score"] = float(prob)
            force_line = bool(c.get("line")) and c["rise"] >= LINE_FORCE_RISE
            c["counted"] = bool(prob >= thr or force_line)
            c["shown"] = bool(prob >= SHOW_FROM or force_line)
    else:
        for c in candidates:
            c["score"] = None
            if c.get("line") and c["rise"] >= LINE_FORCE_RISE:
                c["counted"] = True
                c["shown"] = True
            else:
                c["shown"] = c["area"] >= 30 and c["rise"] >= 30
                c["counted"] = c["shown"] and c["rise"] >= 45 and c["rise_snr"] >= 10
    return candidates


def marks_from_scores(candidates):
    return [
        make_mark(c["x"], c["y"], mark_radius(c), c["counted"], candidate=c)
        for c in candidates
        if c["shown"]
    ]


def count_image(path, reviewed_marks=None, save_to=None):
    img = cv2.imread(path)
    if img is None or min(img.shape[:2]) < SMALLEST_SIDE:
        return None

    candidates, bands = find_candidates(img, has_caption(path))
    active = [c for c in candidates if not c["skip"]]
    bg_type = background_of(img)

    if reviewed_marks is not None:
        marks = sort_marks([dict(m) for m in reviewed_marks], active)
    else:
        marks = marks_from_scores(score_candidates(active, bg_type))
        marks.extend(make_mark(b["x"], b["y"], 40, True, band=True) for b in bands)

    if save_to:
        save_marked_picture(img, marks, save_to)

    return {
        "background": bg_type,
        "marks": marks,
        "count": sum(m["on"] for m in marks),
        "kinds": category_counts(marks),
        "width": img.shape[1],
        "height": img.shape[0],
    }


def marked_path(path, root):
    rel_jpg = os.path.splitext(os.path.relpath(path, root))[0] + ".jpg"
    return os.path.join(MARKED_FOLDER, os.path.basename(os.path.abspath(root)), rel_jpg)


def count_one(job):
    return count_image(*job)


def match_particles(candidates, particles):
    labels = [0] * len(candidates)
    if not particles:
        return labels, 0
    if not candidates:
        return labels, len(particles)

    sentinel = 1e6
    cost = np.full((len(particles), len(candidates)), sentinel, dtype=float)
    for p_idx, pt in enumerate(particles):
        px, py, pr = pt["x"], pt["y"], pt["r"]
        for c_idx, c in enumerate(candidates):
            center_dist = np.hypot(c["x"] - px, c["y"] - py)
            dx = max(c["left"] - px, px - (c["left"] + c["width"]), 0)
            dy = max(c["top"] - py, py - (c["top"] + c["height"]), 0)
            box_dist = np.hypot(dx, dy)
            if center_dist <= pr + 8 or box_dist <= min(pr, 14):
                cost[p_idx, c_idx] = center_dist

    row_ind, col_ind = linear_sum_assignment(cost)
    matched = set()
    for p_idx, c_idx in zip(row_ind, col_ind):
        if cost[p_idx, c_idx] >= sentinel or candidates[c_idx]["skip"]:
            continue
        labels[c_idx] = 1
        matched.add(p_idx)

    return labels, len(particles) - len(matched)


def remeasure_reviews(reviewed, progress=None):
    rows = training.read_rows()
    up_to_date = {r["image"] for r in rows if r.get("detector") == str(DETECTOR_VERSION)}
    updated = 0

    for img_path, marks in reviewed.items():
        if img_path in up_to_date or not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        candidates, _ = find_candidates(img, has_caption(img_path))
        pos = [m for m in marks if m["on"] and not m.get("band")]
        labels, missed = match_particles(candidates, pos)
        training.save_reviewed_image(img_path, background_of(img), candidates, labels, missed)
        updated += 1
        if progress:
            progress(updated)

    return updated


def summarise(images, key):
    agg = {}
    for entry in images:
        bucket = agg.setdefault(entry[key], {"images": 0, "total": 0, "counts": []})
        bucket["images"] += 1
        bucket["total"] += entry["count"]
        bucket["counts"].append(entry["count"])
    for bucket in agg.values():
        bucket["average"] = bucket["total"] / bucket["images"]
    return dict(sorted(agg.items(), key=lambda kv: natural_order(kv[0])))


def results_folder(root):
    return os.path.join(MARKED_FOLDER, os.path.basename(os.path.abspath(root)), "results")


def result_file(path, root):
    flat = os.path.relpath(path, root).replace(os.sep, "__").replace("/", "__")
    return os.path.join(results_folder(root), flat + ".json")


def run_key():
    model_path = os.path.join(HERE, "model.pkl")
    mtime = int(os.path.getmtime(model_path)) if os.path.exists(model_path) else 0
    return f"{DETECTOR_VERSION}-{mtime}"


def work(root, batch=BATCH):
    os.makedirs(results_folder(root), exist_ok=True)
    key = run_key()
    pending = []

    for img_path in list_images(root):
        if os.path.getsize(img_path) < 50_000:
            continue
        res_path = result_file(img_path, root)
        tries = 0
        if os.path.exists(res_path):
            try:
                with open(res_path, encoding="utf-8") as fh:
                    saved = json.load(fh)
                if saved.get("key") == key and saved.get("state") in ("done", "skipped", "not a photo"):
                    continue
                if saved.get("key") == key:
                    tries = saved.get("tries", 0)
            except (OSError, ValueError):
                tries = 0
        pending.append((img_path, res_path, tries))

    shard_spec = os.environ.get("MP_SHARD", "")
    if shard_spec:
        k, n = (int(tok) for tok in shard_spec.split("/"))
        subset = [item for idx, item in enumerate(pending) if idx % n == k]
    else:
        subset = pending

    batch = int(os.environ.get("MP_BATCH", batch))
    time_limit = float(os.environ.get("MP_SECONDS", 0))
    t0 = time.monotonic()

    for img_path, res_path, tries in subset[:batch]:
        if time_limit and (time.monotonic() - t0) > time_limit:
            break
        rel_name = os.path.relpath(img_path, root)
        if tries >= 2:
            rec = {"key": key, "state": "skipped", "image": rel_name, "tries": tries}
            print(rel_name, "SKIPPED: crashed twice", flush=True)
        else:
            with open(res_path, "w", encoding="utf-8") as fh:
                json.dump({"key": key, "state": "started", "image": rel_name, "tries": tries + 1}, fh)
            try:
                res = count_image(img_path, save_to=marked_path(img_path, root))
            except Exception as exc:
                rec = {"key": key, "state": "skipped", "image": rel_name, "error": str(exc)}
                print(rel_name, "SKIPPED:", type(exc).__name__, exc, flush=True)
            else:
                if res is None:
                    rec = {"key": key, "state": "not a photo", "image": rel_name}
                else:
                    sample_dir = folder_of(img_path, root)
                    rec = {
                        "key": key,
                        "state": "done",
                        "image": rel_name,
                        "folder": sample_dir,
                        "bottle": bottle_of(sample_dir),
                        "background": res["background"],
                        "count": res["count"],
                        "kinds": res["kinds"],
                        "marks": res["marks"],
                    }
                    nonzero = ", ".join(f"{k}: {v}" for k, v in res["kinds"].items() if v)
                    print(rel_name, res["count"], "|", nonzero, flush=True)

        with open(res_path, "w", encoding="utf-8") as fh:
            json.dump(rec, fh)

    return max(len(pending) - batch, 0)


def collect(root):
    key = run_key()
    completed, skipped, missing = [], [], []

    for img_path in list_images(root):
        if os.path.getsize(img_path) < 50_000:
            continue
        rel_name = os.path.relpath(img_path, root)
        res_path = result_file(img_path, root)
        try:
            with open(res_path, encoding="utf-8") as fh:
                saved = json.load(fh)
        except (OSError, ValueError):
            missing.append(rel_name)
            continue

        if saved.get("key") != key or saved.get("state") == "started":
            missing.append(rel_name)
        elif saved["state"] == "done":
            completed.append(saved)
        elif saved["state"] == "skipped":
            skipped.append(rel_name)

    out_dir = os.path.join(MARKED_FOLDER, os.path.basename(os.path.abspath(root)))
    cat_cols = list(category_counts([]).keys())

    with open(os.path.join(out_dir, "counts.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["bottle", "folder", "image", "background", "count"] + cat_cols)
        for rec in completed:
            writer.writerow(
                [rec["bottle"], rec["folder"], rec["image"], rec["background"], rec["count"]]
                + [rec["kinds"][c] for c in cat_cols]
            )
        for name in skipped:
            writer.writerow(["", "", name, "SKIPPED - could not be counted", ""])
        for name in missing:
            writer.writerow(["", "", name, "NOT COUNTED YET - run run_count.bat again", ""])

    with open(os.path.join(out_dir, "particles.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["folder", "image", "x", "y", "radius", "kind number", "kind"])
        for rec in completed:
            for mk in rec["marks"]:
                if not mk["on"]:
                    continue
                is_band = mk.get("band")
                cat_num = "" if is_band else mk.get("cat", NOT_SORTED)
                cat_lbl = "glowing band" if is_band else CATEGORIES.get(cat_num, "not sorted")
                writer.writerow([rec["folder"], rec["image"], mk["x"], mk["y"], mk["r"], cat_num, cat_lbl])

    print()
    for grp_name, stats in summarise(completed, "folder").items():
        print(f"{grp_name:14} {stats['images']:4d} images {stats['total']:6d} particles   average {stats['average']:.1f}")
    if skipped:
        print(f"\n{len(skipped)} photo(s) skipped:", ", ".join(skipped))
    if missing:
        print(f"\n{len(missing)} photo(s) pending; re-run to complete.")
    print(f"\nOutput saved in: {out_dir}")
    return len(missing)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "work":
        sys.exit(3 if work(sys.argv[2]) == 0 else 0)
    elif mode == "collect":
        collect(sys.argv[2])
    else:
        while work(mode):
            pass
        collect(mode)
