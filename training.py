"""Model training and persistence for dark- and bright-background microscopy frames."""

import csv
import os
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from detector import DETECTOR_VERSION, FEATURES

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "training_data.csv")
MODEL_FILE = os.path.join(HERE, "model.pkl")
COLUMNS = ["image", "background", "is_particle", "detected", "detector"] + FEATURES

MIN_IMAGES = 10
LOG_FEATURES = 11
_MONOTONIC_COLS = frozenset({"speck_snr", "blob_snr", "speck_vs_clutter", "blob_vs_clutter"})


def same_image(path_a, path_b):
    norm_a = path_a.replace(os.sep, "/")
    norm_b = path_b.replace(os.sep, "/")
    return norm_a == norm_b or norm_a.endswith("/" + norm_b) or norm_b.endswith("/" + norm_a)


def read_rows():
    if not os.path.exists(DATA_FILE):
        return []
    with open(DATA_FILE, newline="") as fh:
        raw_rows = list(csv.DictReader(fh))

    unique_names = list(dict.fromkeys(r["image"] for r in raw_rows))
    last_idx = {}
    for idx, row in enumerate(raw_rows):
        last_idx[row["image"]] = idx

    stale = set()
    for i, a in enumerate(unique_names):
        base_a = os.path.basename(a)
        for b in unique_names[i + 1:]:
            if base_a == os.path.basename(b) and same_image(a, b):
                stale.add(a if last_idx[a] < last_idx[b] else b)

    return [r for r in raw_rows if r["image"] not in stale]


def number(val):
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def write_rows(rows):
    with open(DATA_FILE, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def save_reviewed_image(image, background, candidates, labels, missed):
    kept = [r for r in read_rows() if not same_image(r["image"], image)]

    for cand, lbl in zip(candidates, labels):
        if cand["skip"]:
            continue
        entry = {
            "image": image,
            "background": background,
            "is_particle": int(lbl),
            "detected": 1,
            "detector": DETECTOR_VERSION,
        }
        for feat in FEATURES:
            entry[feat] = repr(float(cand[feat]))
        kept.append(entry)

    for _ in range(missed):
        entry = {
            "image": image,
            "background": background,
            "is_particle": 1,
            "detected": 0,
            "detector": DETECTOR_VERSION,
        }
        for feat in FEATURES:
            entry[feat] = 0
        kept.append(entry)

    write_rows(kept)


def to_model_input(measurements):
    X = np.asarray(measurements, dtype=float).reshape(-1, len(FEATURES))
    X[:, :LOG_FEATURES] = np.log1p(np.clip(X[:, :LOG_FEATURES], 0.0, None))
    return X


def new_model():
    mono = [1 if col in _MONOTONIC_COLS else 0 for col in FEATURES]
    return HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.05,
        max_leaf_nodes=4,
        min_samples_leaf=15,
        l2_regularization=5.0,
        monotonic_cst=mono,
        random_state=0,
    )


def train_one_kind(rows):
    img_names = sorted({r["image"] for r in rows})
    gt_counts = {name: 0 for name in img_names}
    for r in rows:
        gt_counts[r["image"]] += int(r["is_particle"])

    det_rows = [r for r in rows if r["detected"] == "1"]
    X = to_model_input([[number(r.get(f)) for f in FEATURES] for r in det_rows])
    y = np.array([int(r["is_particle"]) for r in det_rows])
    groups = np.array([r["image"] for r in det_rows])

    oof_probs = np.zeros(len(det_rows), dtype=float)
    cv = GroupKFold(n_splits=min(7, len(img_names)))
    for tr_idx, va_idx in cv.split(X, y, groups):
        clf = new_model()
        clf.fit(X[tr_idx], y[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X[va_idx])[:, 1]

    gt_total = sum(gt_counts.values())
    best_cfg = None
    for thr in np.arange(0.05, 0.96, 0.025):
        pred_counts = {
            name: int(((groups == name) & (oof_probs >= thr)).sum())
            for name in img_names
        }
        diff = abs(sum(pred_counts.values()) - gt_total)
        if best_cfg is None or diff < best_cfg[0]:
            best_cfg = (diff, float(thr), pred_counts)

    _, threshold, pred_counts = best_cfg
    tp = int(((oof_probs >= threshold) & (y == 1)).sum())
    fp = int(((oof_probs >= threshold) & (y == 0)).sum())

    mae = float(np.mean([abs(pred_counts[n] - gt_counts[n]) for n in img_names]))
    worst_cases = sorted(
        ([os.path.basename(n), gt_counts[n], pred_counts[n]] for n in img_names),
        key=lambda item: -abs(item[1] - item[2]),
    )[:6]

    report = {
        "images": len(img_names),
        "your_total": gt_total,
        "model_total": sum(pred_counts.values()),
        "error_per_image": round(mae, 2),
        "correct_share": round(tp / max(tp + fp, 1), 2),
        "found_share": round(tp / max(gt_total, 1), 2),
        "worst": worst_cases,
    }

    final_clf = new_model()
    final_clf.fit(X, y)
    return final_clf, threshold, report


def train():
    all_rows = read_rows()
    models = {}
    summary = {}

    for bg_type in ("dark", "bright"):
        subset = [r for r in all_rows if r["background"] == bg_type]
        n_imgs = len({r["image"] for r in subset})
        n_pos = sum(int(r["is_particle"]) for r in subset if r["detected"] == "1")
        if n_imgs < MIN_IMAGES or n_pos < 20:
            summary[bg_type] = {"images": n_imgs, "trained": False}
            continue
        clf, thr, metrics = train_one_kind(subset)
        models[bg_type] = {"model": clf, "threshold": thr}
        summary[bg_type] = {**metrics, "trained": True}

    with open(MODEL_FILE, "wb") as fh:
        pickle.dump(models, fh)
    return summary


def load_models():
    try:
        with open(MODEL_FILE, "rb") as fh:
            loaded = pickle.load(fh)
        if all(entry["model"].n_features_in_ == len(FEATURES) for entry in loaded.values()):
            return loaded
    except Exception:
        pass
    train()
    with open(MODEL_FILE, "rb") as fh:
        return pickle.load(fh)


if __name__ == "__main__":
    for bg_kind, info in train().items():
        print(bg_kind, info)
