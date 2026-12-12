"""Candidate particle extraction, cluster splitting, and feature measurement for fluorescence microscopy."""

import cv2
import numpy as np

cv2.setNumThreads(1)

FEATURES = [
    "area", "core_area", "speck_contrast", "blob_contrast", "rise",
    "speck_snr", "blob_snr", "rise_snr", "speck_vs_clutter", "blob_vs_clutter",
    "clutter", "hue", "saturation", "solidity", "elongation", "fill",
    "pieces", "dip", "group_area",
]
DETECTOR_VERSION = 4

CAPTION_ROWS = 34
SPECK_MIN = 2.5
BLOB_MIN = 2.0
RISE_MIN = 14.0
BAND_SHRINK = 8

# Cluster splitting thresholds
SPLIT_DIP_NOISE = 3.0
SPLIT_DIP_SHARE = 0.25
SPLIT_LARGEST = 20000
SHAPE_MIN_AREA = 60
SHAPE_MIN_RADIUS = 3.0
SHAPE_NECK = 0.72
BODY_SHARE = 0.2
NOTCH_DEPTH = 0.08
NOTCH_NECK = 0.85
SHELF_STEP = 0.5
DEEP_DIP = 0.5
SMALL_PAIR_AREA = 400
SMALL_PAIR_DIP = 0.25
FIBRE_ELONGATION = 4.0

# Filter paper masking & rim rejection
PAPER_STEP = 10.0
PAPER_RATIO = 1.8
PAPER_CUT = 0.2
OUTSIDE_LEVEL = 0.15
OUTSIDE_SMALLEST = 0.02
OUTSIDE_THICK = 40
PAPER_SMALLEST = 0.02
EDGE_TRIM = 3
EDGE_ZONE = 45
EDGE_GLOW_LENGTH = 60
EDGE_GLOW_STEP = 8.0
DARK_CENTRE = 3.0

# Fibre & continuous line grouping
FIBRE_MAX_WIDTH = 10.0
FIBRE_MIN_RATIO = 2.0
FIBRE_BEND = 45
SAME_PLACE = 0.45

LINE_GAP = 5
LINE_MIN_LENGTH = 80
LINE_RATIO = 10.0
LINE_MAX_WIDTH = 16.0
LINE_SOLID = 0.7
LINE_BRIGHT = 0.3

_K3 = np.ones((3, 3), dtype=np.uint8)
_K5 = np.ones((5, 5), dtype=np.uint8)


def brightness(img):
    b, g, r = cv2.split(img)
    return cv2.max(cv2.max(b, g), r).astype(np.float32)


def usable_area(img, has_caption):
    h, w = img.shape[:2]
    mask = np.ones((h, w), dtype=np.uint8)
    if not has_caption:
        return mask

    mask[:int(round(h / 1024.0 * CAPTION_ROWS))] = 0
    mask[h - int(h * 0.16):, :int(w * 0.17)] = 0

    # Trim uniform light-grey footer strip if present
    lum = img.max(axis=2)
    row = h
    while row > h - 60 and lum[row - 1].mean() > 120 and lum[row - 1].std() < 25:
        row -= 1
    if row < h:
        mask[max(row - 2, 0):] = 0
    return mask


def noise_level(vals):
    med = np.median(vals)
    return 1.4826 * np.median(np.abs(vals - med)) + 1e-3


def hide_caption(lum, usable):
    fill_val = float(np.median(lum[usable > 0]))
    return np.where(usable > 0, lum, fill_val).astype(np.float32)


def contrast_maps(img, has_caption, outside=None):
    lum = brightness(img)
    usable = usable_area(img, has_caption)
    if has_caption:
        lum = hide_caption(lum, usable)
    if outside is not None:
        lum = fill_outside(lum, outside)
        usable = usable * (~outside).astype(np.uint8)

    h, w = lum.shape
    sharp = cv2.GaussianBlur(lum, (0, 0), 1.2)
    specks = sharp - cv2.GaussianBlur(lum, (0, 0), 6)
    blobs = cv2.GaussianBlur(lum, (0, 0), 3) - cv2.GaussianBlur(lum, (0, 0), 15)

    qtr = cv2.resize(lum, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg_qtr = cv2.medianBlur(np.clip(qtr, 0, 255).astype(np.uint8), 31).astype(np.float32)
    bg = cv2.resize(bg_qtr, (w, h), interpolation=cv2.INTER_LINEAR)
    rise = sharp - bg

    valid = usable > 0
    blob_sigma = noise_level(blobs[valid])
    clamped = np.minimum(blobs ** 2, (6.0 * blob_sigma) ** 2)
    clutter = np.sqrt(np.maximum(cv2.boxFilter(clamped, -1, (65, 65)), 0.0))

    return {
        "bright": lum,
        "usable": usable,
        "specks": specks,
        "blobs": blobs,
        "rise": rise,
        "clutter": clutter,
        "speck_noise": noise_level(specks[valid]),
        "blob_noise": blob_sigma,
        "rise_noise": noise_level(rise[valid]),
    }


def find_bands(img, has_caption=False):
    lum = brightness(img)
    if has_caption:
        lum = hide_caption(lum, usable_area(img, True))

    inv = 1.0 / BAND_SHRINK
    small = cv2.resize(lum, None, fx=inv, fy=inv, interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(np.clip(small, 0, 255).astype(np.uint8), 5).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), 2)
    base = np.percentile(small, 10)

    glow = (small - base > 22.0).astype(np.uint8)
    glow = cv2.morphologyEx(glow, cv2.MORPH_CLOSE, _K5)
    n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(glow, 8)

    band_map = np.zeros(glow.shape, dtype=np.int32)
    bands = []

    if glow.sum() / glow.size <= 0.55:
        dist = cv2.distanceTransform(glow, cv2.DIST_L2, 3)
        k13 = np.ones((13, 13), dtype=np.uint8)
        for lbl in range(1, n_cc):
            frac = stats[lbl, cv2.CC_STAT_AREA] / float(glow.size)
            if frac < 0.02 or frac > 0.45:
                continue
            reg = cc_lbl == lbl
            ring = (cv2.dilate(reg.astype(np.uint8), k13) > 0) & (glow == 0)
            if ring.sum() < 20 or (small[reg].mean() + 5.0) / (small[ring].mean() + 5.0) < 1.6:
                continue
            bid = len(bands) + 1
            band_map[reg] = bid
            ys, xs = np.nonzero(reg)
            peak_i = int(np.argmax(dist[reg]))
            bands.append({
                "number": bid,
                "x": float(xs[peak_i] * BAND_SHRINK + BAND_SHRINK / 2.0),
                "y": float(ys[peak_i] * BAND_SHRINK + BAND_SHRINK / 2.0),
                "narrow": bool(dist[reg].max() <= 5),
            })

    h, w = lum.shape
    return cv2.resize(band_map, (w, h), interpolation=cv2.INTER_NEAREST), bands


def split_by_height(height, mask, min_dip, min_share, min_peak):
    """Watershed-like descending union-find peak segmentation."""
    h, w = mask.shape
    active_idx = np.flatnonzero(mask)
    vals_flat = height.ravel()
    order = active_idx[np.argsort(-vals_flat[active_idx], kind="stable")].tolist()
    levels = vals_flat.tolist()

    owner_flat = [-1] * (h * w)
    parent = []
    peak_val = []
    dip_val = []

    def find_root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for idx in order:
        r, c = divmod(idx, w)
        cur_lvl = levels[idx]
        adj_roots = set()
        for rr in (r - 1, r, r + 1):
            if 0 <= rr < h:
                row_off = rr * w
                for cc in (c - 1, c, c + 1):
                    if 0 <= cc < w:
                        own = owner_flat[row_off + cc]
                        if own >= 0:
                            adj_roots.add(find_root(own))

        if not adj_roots:
            nid = len(parent)
            parent.append(nid)
            peak_val.append(cur_lvl)
            dip_val.append(np.inf)
            owner_flat[idx] = nid
            continue

        if len(adj_roots) == 1:
            owner_flat[idx] = adj_roots.pop()
            continue

        ranked = sorted(adj_roots, key=lambda n: -peak_val[n])
        top_root = ranked[0]
        for sub in ranked[1:]:
            drop = peak_val[sub] - cur_lvl
            if peak_val[sub] >= min_peak and drop >= min_dip and drop >= min_share * peak_val[sub]:
                dip_val[sub] = min(dip_val[sub], drop / max(peak_val[sub], 1e-6))
            else:
                parent[sub] = top_root
        owner_flat[idx] = top_root

    owner = np.array(owner_flat, dtype=np.int64).reshape(h, w)
    parts = np.zeros((h, w), dtype=np.int32)
    remap = {}
    depths = []
    for i in range(len(parent)):
        if find_root(i) == i:
            remap[i] = len(remap) + 1
            depths.append(dip_val[i])

    valid = owner >= 0
    parts[valid] = [remap[find_root(i)] for i in owner[valid]]
    finite = [d for d in depths if np.isfinite(d)]
    fallback = max(finite) if finite else 1.0
    depths = [d if np.isfinite(d) else fallback for d in depths]
    return parts, len(remap), depths


def elongation_of(mask):
    ys, xs = np.nonzero(mask)
    if len(ys) < 5:
        return 1.0
    _, (s1, s2), _ = cv2.minAreaRect(np.stack([xs, ys], axis=1).astype(np.int32))
    return (max(s1, s2) + 1.0) / (min(s1, s2) + 1.0)


def nearest_owner(owner):
    if (owner > 0).all():
        return owner
    _, labels = cv2.distanceTransformWithLabels(
        (owner == 0).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    pos = owner > 0
    lut[labels[pos]] = owner[pos]
    return np.where(pos, owner, lut[labels])


def thickness_of(mask):
    padded = np.pad(mask.astype(np.uint8), 1)
    return cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]


def split_by_waist(piece, smooth):
    peak = float(smooth[piece].max())
    max_thick = float(thickness_of(piece).max())
    best = None

    for frac in (0.0, 0.2, 0.35, 0.5, 0.65):
        lvl_mask = (piece & (smooth >= frac * peak)) if frac else piece
        n_cc, cc_lbl = cv2.connectedComponents(lvl_mask.astype(np.uint8), connectivity=8)
        min_px = SHAPE_MIN_AREA * (0.5 if frac else 1.0)
        for idx in range(1, n_cc):
            sub = cc_lbl == idx
            if sub.sum() < min_px or elongation_of(sub) >= FIBRE_ELONGATION:
                continue
            dt = cv2.GaussianBlur(thickness_of(sub), (0, 0), 0.7) * sub
            min_rad = max(SHAPE_MIN_RADIUS, 0.3 * max_thick)
            lobes, n_lobes, depths = split_by_height(dt, sub, 1.0, 1.0 - SHAPE_NECK, min_rad)
            valid_lobes = [
                (lobes == k, depths[k - 1])
                for k in range(1, n_lobes + 1)
                if (lobes == k).sum() >= 12
            ]
            if len(valid_lobes) >= 2 and (best is None or len(valid_lobes) > len(best)):
                best = valid_lobes

    if best is None:
        return None
    owner = np.zeros(piece.shape, dtype=np.int32)
    for k, (lobe, _) in enumerate(best, 1):
        owner[lobe] = k
    owner = nearest_owner(owner)
    return [((owner == k) & piece, d) for k, (_, d) in enumerate(best, 1)]


def split_by_notches(piece, rounds=2):
    area = int(piece.sum())
    if area < SHAPE_MIN_AREA:
        return None

    padded = np.pad(piece.astype(np.uint8), 1)
    contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 12:
        return None

    try:
        hull_idx = cv2.convexHull(cnt, returnPoints=False)
        defects = cv2.convexityDefects(cnt, hull_idx)
    except cv2.error:
        return None
    if defects is None:
        return None

    eq_rad = np.sqrt(area / np.pi)
    min_depth = max(1.2, NOTCH_DEPTH * eq_rad)
    notches = [
        tuple(cnt[d[2]][0])
        for d in defects.reshape(-1, 4)
        if d[3] / 256.0 >= min_depth
    ]
    if len(notches) < 2:
        return None

    dt = thickness_of(padded > 0)
    best_cut = None
    for i in range(len(notches)):
        ax, ay = notches[i]
        for j in range(i + 1, len(notches)):
            bx, by = notches[j]
            seg_len = np.hypot(ax - bx, ay - by)
            if seg_len < 3:
                continue
            sliced = padded.copy()
            cv2.line(sliced, (int(ax), int(ay)), (int(bx), int(by)), 0, 2)
            n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(sliced, connectivity=4)
            if n_cc < 3:
                continue
            top2 = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:2] + 1
            areas = stats[top2, cv2.CC_STAT_AREA]
            if areas.min() < max(12, 0.08 * area):
                continue
            min_w = min(dt[cc_lbl == k].max() for k in top2)
            ratio = seg_len / (2.0 * min_w)
            if ratio <= NOTCH_NECK and (best_cut is None or ratio < best_cut[0]):
                best_cut = (ratio, cc_lbl, top2)

    if best_cut is None:
        return None

    _, cc_lbl, top2 = best_cut
    owner = np.zeros(padded.shape, dtype=np.int32)
    for k, lbl in enumerate(top2, 1):
        owner[cc_lbl == lbl] = k
    owner = (nearest_owner(owner) * (padded > 0))[1:-1, 1:-1]
    halves = [owner == 1, owner == 2]
    if rounds <= 1:
        return halves

    out = []
    for half in halves:
        out.extend(split_by_notches(half, rounds - 1) or [half])
    return out


def split_by_shoulder(piece, smooth, noise):
    peak = float(smooth[piece].max())
    if peak < 6.0 * noise or piece.sum() < SHAPE_MIN_AREA:
        return None

    for core_frac in (0.6, 0.75):
        bright_core = piece & (smooth >= core_frac * peak)
        n_cc, _ = cv2.connectedComponents(bright_core.astype(np.uint8), connectivity=8)
        if n_cc != 2 or bright_core.sum() < 12:
            continue
        dist_from_core = cv2.distanceTransform((~bright_core).astype(np.uint8), cv2.DIST_L2, 3)

        for lvl_frac in (0.08, 0.14, 0.22, 0.32):
            lvl = lvl_frac * peak
            if lvl < 4.0 * noise:
                continue
            sub = piece & (smooth >= lvl)
            perim = sub & ~cv2.erode(sub.astype(np.uint8), _K3).astype(bool)
            if perim.sum() < 8:
                continue
            rim_w = float(np.percentile(dist_from_core[perim], 25))
            shelf = sub & (dist_from_core > rim_w + 3.0)
            n_sh, sh_lbl = cv2.connectedComponents(shelf.astype(np.uint8), connectivity=8)

            seeds = []
            for idx in range(1, n_sh):
                reg = sh_lbl == idx
                if reg.sum() < 15 or thickness_of(reg).max() < 2.0:
                    continue
                q75 = float(np.percentile(smooth[reg], 75))
                if q75 > min(core_frac - 0.12, SHELF_STEP) * peak:
                    continue
                seeds.append((reg, 1.0 - q75 / peak))

            if not seeds:
                continue

            owner = bright_core.astype(np.int32)
            if len(seeds) >= 2:
                if bright_core.sum() < min(reg.sum() for reg, _ in seeds):
                    owner[:] = 0
                else:
                    return None
            for k, (reg, _) in enumerate(seeds, 2):
                owner[reg] = k
            owner = nearest_owner(owner) * piece

            res = [((owner == k) & piece, d) for k, (_, d) in enumerate(seeds, 2)]
            if (owner == 1).any():
                res = [((owner == 1) & piece, max(d for _, d in seeds))] + res
            return [(reg, d) for reg, d in res if reg.sum() >= 3]
    return None


def contact_ratio(a, b):
    dil = cv2.dilate(b.astype(np.uint8), _K3) > 0
    seam = int((a & dil).sum())
    width = 2.0 * min(thickness_of(a).max(), thickness_of(b).max())
    return seam / max(width, 1.0)


def touching_borders(owner):
    h, w = owner.shape
    padded = np.pad(owner, 1)
    ctr = padded[1:-1, 1:-1].ravel()
    pix_ids = np.arange(h * w)
    hits = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nbr = padded[1 + dr:1 + dr + h, 1 + dc:1 + dc + w].ravel()
            mask = (ctr > 0) & (nbr > 0) & (ctr != nbr)
            if mask.any():
                hits.append(np.stack([pix_ids[mask], ctr[mask], nbr[mask]], axis=1))
    if not hits:
        return {}
    uniq = np.unique(np.concatenate(hits), axis=0)
    keys, counts = np.unique(uniq[:, 1:], axis=0, return_counts=True)
    return {(int(a), int(b)): int(n) for (a, b), n in zip(keys, counts)}


def merge_flat_borders(owner, depths, pieces_ok):
    thick = {int(n): float(thickness_of(owner == n).max()) for n in np.unique(owner) if n > 0}
    sizes = {int(n): int((owner == n).sum()) for n in thick}

    for _ in range(len(thick)):
        borders = touching_borders(owner)
        worst = None
        for (a, b), seam in borders.items():
            if a >= b and (b, a) in borders:
                continue
            min_d = min(depths[a], depths[b])
            if min_d >= DEEP_DIP:
                continue
            if sizes[a] + sizes[b] < SMALL_PAIR_AREA and min_d >= SMALL_PAIR_DIP:
                continue
            ratio = max(seam, borders.get((b, a), 0)) / max(2.0 * min(thick[a], thick[b]), 1.0)
            if ratio > pieces_ok and (worst is None or ratio > worst[0]):
                worst = (ratio, a, b)
        if worst is None:
            break
        _, a, b = worst
        owner[owner == b] = a
        depths[a] = max(depths[a], depths[b])
        thick[a] = float(thickness_of(owner == a).max())
        sizes[a] += sizes.pop(b)
        del thick[b]

    return owner, depths


def fibre_shape(mask):
    dt = thickness_of(mask)
    width = 2.0 * max(float(np.percentile(dt[mask], 90)), 0.5)
    return width, float(mask.sum()) / width


def is_fibre_piece(mask):
    if mask.sum() < 12:
        return False
    width, length = fibre_shape(mask)
    return width <= FIBRE_MAX_WIDTH and length >= FIBRE_MIN_RATIO * width


def direction_of(mask):
    ys, xs = np.nonzero(mask)
    if len(ys) < 3:
        return 0.0
    cov = np.cov(np.stack([xs, ys]).astype(np.float64))
    _, vecs = np.linalg.eigh(cov)
    return float(np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1])) % 180.0)


def tidy_pieces(pieces, smooth):
    while len(pieces) > 1:
        owner = np.zeros(pieces[0][0].shape, dtype=np.int32)
        centroids = []
        for k, (m, _, _) in enumerate(pieces, 1):
            owner[m] = k
            ys, xs = np.nonzero(m)
            wt = np.clip(smooth[m], 0.0, None) + 1e-3
            centroids.append((
                float(xs @ wt / wt.sum()),
                float(ys @ wt / wt.sum()),
                float(np.sqrt(m.sum() / np.pi)),
            ))

        borders = touching_borders(owner)
        is_fib = [is_fibre_piece(m) for m, _, _ in pieces]
        merge_pair = None

        for i in range(len(pieces)):
            xi, yi, ri = centroids[i]
            for j in range(i + 1, len(pieces)):
                xj, yj, rj = centroids[j]
                coincident = np.hypot(xi - xj, yi - yj) < SAME_PLACE * (ri + rj)
                adj = (i + 1, j + 1) in borders or (j + 1, i + 1) in borders
                aligned_fibre = False
                if adj and is_fib[i] and is_fib[j]:
                    link_ang = float(np.degrees(np.arctan2(yj - yi, xj - xi)) % 180.0)
                    diffs = [abs(direction_of(pieces[idx][0]) - link_ang) for idx in (i, j)]
                    aligned_fibre = all(min(d, 180.0 - d) < FIBRE_BEND for d in diffs)
                if coincident or aligned_fibre:
                    merge_pair = (i, j)
                    break
            if merge_pair is not None:
                break

        if merge_pair is None:
            break
        i, j = merge_pair
        merged = (pieces[i][0] | pieces[j][0], max(pieces[i][1], pieces[j][1]), pieces[i][2])
        pieces = [p for idx, p in enumerate(pieces) if idx not in merge_pair] + [merged]

    if len(pieces) == 1:
        return [(pieces[0][0], pieces[0][1], "none")]
    return pieces


def split_spot(pixels, joined, window_rise, rise_noise, core_mask):
    area = int(pixels.sum())
    if area > SPLIT_LARGEST or area < 6:
        return [(pixels, 1.0, "none")]

    fibre_like = elongation_of(pixels) >= FIBRE_ELONGATION or is_fibre_piece(pixels)
    dip_share = SPLIT_DIP_SHARE * (2.0 if fibre_like else 1.0)
    smooth = cv2.GaussianBlur(window_rise, (0, 0), 1.0)
    min_dip = SPLIT_DIP_NOISE * rise_noise

    parts, n_parts, depths = split_by_height(smooth, joined, min_dip, dip_share, min_dip)
    kept = []
    for k in range(1, n_parts + 1):
        reg = (parts == k) & pixels
        if reg.sum() >= 3 and (reg & core_mask).any():
            kept.append((reg, depths[k - 1]))

    clue = "dip" if len(kept) > 1 else "none"
    multi_peak = len(kept) > 1

    if len(kept) <= 1:
        kept = [(pixels, 1.0)]
    else:
        owner = np.zeros(pixels.shape, dtype=np.int32)
        depth_map = {}
        for k, (reg, d) in enumerate(kept, 1):
            owner[reg] = k
            depth_map[k] = d
        owner = nearest_owner(owner) * pixels
        owner, depth_map = merge_flat_borders(owner, depth_map, NOTCH_NECK)
        kept = [(owner == k, depth_map[k]) for k in np.unique(owner) if k > 0]
        if len(kept) <= 1:
            clue = "none"

    out = []
    for reg, d in kept:
        if fibre_like or elongation_of(reg) >= FIBRE_ELONGATION:
            out.append((reg, d, clue))
            continue

        peak = float(smooth[reg].max())
        body_raw = reg & (smooth >= max(BODY_SHARE * peak, 4.0 * rise_noise))
        n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(body_raw.astype(np.uint8), connectivity=8)
        if n_cc < 2:
            out.append((reg, d, clue))
            continue

        body = cc_lbl == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
        sub_parts = split_by_waist(body, smooth)
        split_tag = "dip" if multi_peak else "outline"

        for frac in (0.0, 0.4, 0.6):
            if sub_parts:
                break
            lvl = (body & (smooth >= frac * peak)) if frac else body
            n_lv, lv_lbl, lv_stats, _ = cv2.connectedComponentsWithStats(lvl.astype(np.uint8), connectivity=8)
            if n_lv < 2:
                continue
            main_lv = lv_lbl == (1 + int(np.argmax(lv_stats[1:, cv2.CC_STAT_AREA])))
            halves = split_by_notches(main_lv)
            sub_parts = [(h_mask, 0.5) for h_mask in halves] if halves else None

        if not sub_parts:
            sub_parts = split_by_shoulder(reg, smooth, rise_noise)
            split_tag = "shelf"

        if sub_parts:
            owner = np.zeros(reg.shape, dtype=np.int32)
            d_map = {}
            for k, (sp, sd) in enumerate(sub_parts, 1):
                owner[sp] = k
                d_map[k] = min(d, sd)
            owner = nearest_owner(owner) * reg
            out.extend(
                (owner == k, d_map[k], split_tag)
                for k in np.unique(owner)
                if k > 0 and (owner == k).sum() >= 3
            )
        else:
            out.append((reg, d, clue))

    return tidy_pieces(out, smooth)


def paper_area(img, has_caption=False):
    lum = brightness(img)
    if has_caption:
        lum = hide_caption(lum, usable_area(img, True))

    h, w = lum.shape
    small = cv2.resize(lum, (w // BAND_SHRINK, h // BAND_SHRINK), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 1.5)
    dark_lvl = float(np.percentile(small, 2))
    paper_lvl = float(np.percentile(small, 80))

    if paper_lvl - dark_lvl < PAPER_STEP or (paper_lvl + 5.0) / (dark_lvl + 5.0) < PAPER_RATIO:
        return None, None

    thresh = dark_lvl + PAPER_CUT * (paper_lvl - dark_lvl)
    low = cv2.morphologyEx((small < thresh).astype(np.uint8), cv2.MORPH_OPEN, _K3)
    n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(low, connectivity=8)

    border_ids = set(
        np.unique(np.concatenate([cc_lbl[0], cc_lbl[-1], cc_lbl[:, 0], cc_lbl[:, -1]]))
    ) - {0}
    rough = np.zeros(low.shape, dtype=bool)
    for lbl in border_ids:
        reg = cc_lbl == lbl
        if stats[lbl, cv2.CC_STAT_AREA] < OUTSIDE_SMALLEST * low.size:
            continue
        thick = cv2.distanceTransform(np.pad(reg.astype(np.uint8), 1, mode="edge"), cv2.DIST_L2, 3).max()
        if thick * BAND_SHRINK < OUTSIDE_THICK:
            continue
        if small[reg].mean() > dark_lvl + OUTSIDE_LEVEL * (paper_lvl - dark_lvl):
            continue
        rough |= reg

    if not rough.any() or rough.mean() > 0.9:
        return None, None

    fine = cv2.GaussianBlur(lum, (0, 0), 2)
    rough_full = cv2.resize(rough.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    near = cv2.dilate(rough_full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (97, 97))) > 0
    sure = cv2.erode(rough_full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))) > 0

    outside = near & (fine < thresh)
    _, cc_lbl = cv2.connectedComponents(outside.astype(np.uint8), connectivity=8)
    keep_ids = np.unique(cc_lbl[sure & outside])
    outside = np.isin(cc_lbl, keep_ids[keep_ids > 0]) | sure
    outside = cv2.morphologyEx(
        outside.astype(np.uint8),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    ) > 0

    n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats((~outside).astype(np.uint8), connectivity=8)
    on_paper = np.zeros(outside.shape, dtype=bool)
    for lbl in range(1, n_cc):
        if stats[lbl, cv2.CC_STAT_AREA] >= PAPER_SMALLEST * outside.size:
            on_paper |= cc_lbl == lbl
    if not on_paper.any():
        return None, None

    outside = ~on_paper
    trim_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE_TRIM + 1, 2 * EDGE_TRIM + 1))
    padded = np.pad(on_paper.astype(np.uint8), EDGE_TRIM, mode="edge")
    on_paper = cv2.erode(padded, trim_k)[EDGE_TRIM:-EDGE_TRIM, EDGE_TRIM:-EDGE_TRIM] > 0
    return on_paper, outside


def fill_outside(lum, outside):
    keep = (~outside).astype(np.float32)
    scale = 0.25
    sm_lum = cv2.resize(lum * keep, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sm_keep = cv2.resize(keep, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    est = np.full(sm_keep.shape, float(np.median(lum[~outside])), dtype=np.float32)

    for sigma in (24, 12, 6):
        num = cv2.GaussianBlur(sm_lum, (0, 0), sigma)
        den = cv2.GaussianBlur(sm_keep, (0, 0), sigma)
        est = np.where(den > 0.02, num / np.maximum(den, 1e-6), est)

    est_full = cv2.resize(est, (lum.shape[1], lum.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.where(outside, est_full, lum).astype(np.float32)


def dark_rim(mask, box, bright, rise, noise):
    ys, xs = np.nonzero(mask)
    if len(ys) < 20:
        return False

    x, y, w, h = box
    pad = 12
    img_h, img_w = bright.shape
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, img_w), min(y + h + pad, img_h)

    local = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    local[y - y0:y - y0 + h, x - x0:x - x0 + w] = mask
    pts = np.stack([xs + x - x0, ys + y - y0], axis=1).astype(np.int32)
    hull_mask = np.zeros(local.shape, dtype=np.uint8)
    cv2.fillConvexPoly(hull_mask, cv2.convexHull(pts), 1)

    interior = (hull_mask > 0) & (local == 0)
    if not interior.any() or interior.sum() < 0.25 * hull_mask.sum():
        return False

    win = (slice(y0, y1), slice(x0, x1))
    if float(np.mean(rise[win][interior])) < -DARK_CENTRE * noise:
        return True

    ring = (
        (cv2.dilate(hull_mask, np.ones((11, 11), dtype=np.uint8)) > 0)
        & (cv2.dilate(hull_mask, _K3) == 0)
    )
    if ring.sum() < 10:
        return False
    sm = cv2.GaussianBlur(bright[win], (0, 0), 1.5)
    return float(np.mean(sm[interior])) < float(np.median(sm[ring])) - max(DARK_CENTRE * noise, 3.0)


def encloses_a_hole(piece):
    padded = np.pad(piece.astype(np.uint8), 1)
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 1)
    return (flood == 0).sum() > 0.3 * piece.sum()


def find_lines(spot, core):
    k_gap = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (LINE_GAP, LINE_GAP))
    closed = cv2.morphologyEx(spot.astype(np.uint8), cv2.MORPH_CLOSE, k_gap)
    n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    lines = []
    for lbl in range(1, n_cc):
        x, y, w, h, area = stats[lbl]
        if area < 2 * LINE_MIN_LENGTH or max(w, h) < LINE_MIN_LENGTH:
            continue
        win = (slice(y, y + h), slice(x, x + w))
        reg = cc_lbl[win] == lbl
        dt = thickness_of(reg)
        width = 2.0 * max(float(np.percentile(dt[reg], 90)), 1.0)
        length = area / width
        solid = spot[win][reg].mean()
        bright_frac = core[win][reg].mean()
        if encloses_a_hole(reg):
            continue
        if (
            length >= LINE_MIN_LENGTH
            and length / width >= LINE_RATIO
            and width <= LINE_MAX_WIDTH
            and solid >= LINE_SOLID
            and bright_frac >= LINE_BRIGHT
        ):
            full = np.zeros(spot.shape, dtype=bool)
            full[win] = reg
            lines.append(full)
    return lines


def measure_spot(pixels, box, maps, hsv, pieces=1, dip=1.0, group_area=None):
    x, y, w, h = box
    win = (slice(y, y + h), slice(x, x + w))
    ys, xs = np.nonzero(pixels)
    area = int(pixels.sum())

    sp_vals = maps["specks"][win][pixels]
    sp_max = float(sp_vals.max())
    bl_max = float(maps["blobs"][win][pixels].max())
    rs_max = float(maps["rise"][win][pixels].max())

    wt = np.clip(sp_vals, 0.0, None) + 1e-3
    cx = x + float((xs * wt).sum() / wt.sum())
    cy = y + float((ys * wt).sum() / wt.sum())

    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    hull_a = max(cv2.contourArea(cv2.convexHull(pts)), 1.0)
    elong = 1.0
    if len(pts) >= 5:
        _, (s1, s2), _ = cv2.minAreaRect(pts)
        elong = (max(s1, s2) + 1.0) / (min(s1, s2) + 1.0)

    core_sel = sp_vals >= 0.5 * sp_max
    hsv_pix = hsv[win][pixels]
    img_h, img_w = maps["bright"].shape
    clut = float(maps["clutter"][int(np.clip(cy, 0, img_h - 1)), int(np.clip(cx, 0, img_w - 1))])
    bl_noise = maps["blob_noise"]

    return {
        "x": cx,
        "y": cy,
        "left": int(x),
        "top": int(y),
        "width": int(w),
        "height": int(h),
        "area": area,
        "core_area": int(core_sel.sum()),
        "speck_contrast": sp_max,
        "blob_contrast": bl_max,
        "rise": rs_max,
        "speck_snr": sp_max / maps["speck_noise"],
        "blob_snr": bl_max / bl_noise,
        "rise_snr": rs_max / maps["rise_noise"],
        "speck_vs_clutter": sp_max / (clut + bl_noise),
        "blob_vs_clutter": bl_max / (clut + bl_noise),
        "clutter": clut / bl_noise,
        "hue": float(np.median(hsv_pix[core_sel, 0])) if core_sel.any() else float("nan"),
        "saturation": float(np.median(hsv_pix[core_sel, 1])) if core_sel.any() else float("nan"),
        "solidity": float(area / hull_a),
        "elongation": float(elong),
        "fill": float(area / max(w * h, 1)),
        "pieces": float(pieces),
        "dip": float(min(dip, 1.0)),
        "group_area": float(np.log1p(group_area if group_area is not None else area)),
    }


def is_filter_edge(label, labels, box, pixels, maps, has_caption):
    x, y, w, h = box
    img_h, img_w = labels.shape
    if has_caption and y <= int(round(img_h / 1024.0 * CAPTION_ROWS)) + 1:
        return True

    y0, y1 = max(y - 10, 0), min(y + h + 10, img_h)
    x0, x1 = max(x - 10, 0), min(x + w + 10, img_w)
    sub = (labels[y0:y1, x0:x1] == label).astype(np.uint8)
    ring = (
        (cv2.dilate(sub, np.ones((17, 17), dtype=np.uint8)) > 0)
        & (cv2.dilate(sub, _K5) == 0)
        & (maps["usable"][y0:y1, x0:x1] > 0)
    )
    if ring.sum() <= 30:
        return False
    med = np.median(maps["bright"][y:y + h, x:x + w][pixels])
    return bool((maps["bright"][y0:y1, x0:x1][ring] >= med).mean() > 0.35)


def find_candidates(image, has_caption=False, dropped=None):
    paper, outside = paper_area(image, has_caption)
    maps = contrast_maps(image, has_caption, outside)
    specks, blobs, rise = maps["specks"], maps["blobs"], maps["rise"]
    sp_n, bl_n, rs_n = maps["speck_noise"], maps["blob_noise"], maps["rise_noise"]
    valid = maps["usable"] > 0

    core = (
        (specks > max(5.0 * sp_n, SPECK_MIN))
        | (blobs > max(5.0 * bl_n, BLOB_MIN))
        | (rise > max(8.0 * rs_n, 2.0 * RISE_MIN))
    ) & valid
    spot = (
        (specks > max(3.5 * sp_n, 0.7 * SPECK_MIN))
        | (blobs > max(3.5 * bl_n, 0.7 * BLOB_MIN))
        | (rise > max(4.0 * rs_n, RISE_MIN))
    ) & valid

    band_map, bands = find_bands(image, has_caption)

    edge_zone = None
    if paper is not None:
        kept_bands = []
        for b in bands:
            b_mask = band_map == b["number"]
            by = min(int(b["y"]), paper.shape[0] - 1)
            bx = min(int(b["x"]), paper.shape[1] - 1)
            if paper[by, bx] and (b_mask & paper).sum() < 0.5 * paper.sum():
                kept_bands.append(b)
            else:
                band_map[b_mask] = 0
        bands = kept_bands
        core &= paper
        spot &= paper
        edge_dist = cv2.distanceTransform((~outside).astype(np.uint8), cv2.DIST_L2, 3)
        edge_zone = paper & (edge_dist <= EDGE_ZONE)

    lines = find_lines(spot, core)
    on_line = np.zeros(spot.shape, dtype=np.int32)
    for lid, ln in enumerate(lines, 1):
        on_line[ln] = lid

    spot_u8 = spot.astype(np.uint8)
    joined = cv2.dilate(spot_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    has_core = np.zeros(n_cc, dtype=bool)
    has_core[np.unique(cc_lbl[core])] = True

    narrow_bands = {b["number"] for b in bands if b["narrow"]}
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    candidates = []
    for lbl in range(1, n_cc):
        if not has_core[lbl]:
            continue
        box = stats[lbl][:4]
        x, y, w, h = box
        win = (slice(y, y + h), slice(x, x + w))
        grp = cc_lbl[win] == lbl
        pix = grp & (spot_u8[win] > 0)
        grp_area = int(pix.sum())
        if grp_area < 3 or (on_line[win][pix] > 0).mean() >= 0.5:
            continue

        edge_spot = grp_area >= 300 and is_filter_edge(lbl, cc_lbl, box, pix, maps, has_caption)
        parts = split_spot(pix, grp, rise[win], rs_n, core[win])

        for piece, dip, clue in parts:
            if len(parts) == 1:
                pbox = (x, y, w, h)
            else:
                ys, xs = np.nonzero(piece)
                y0, x0 = max(ys.min() - 2, 0), max(xs.min() - 2, 0)
                y1, x1 = min(ys.max() + 3, h), min(xs.max() + 3, w)
                pbox = (x + x0, y + y0, x1 - x0, y1 - y0)
                piece = piece[y0:y1, x0:x1]

            cand = measure_spot(piece, pbox, maps, hsv, pieces=len(parts), dip=dip, group_area=grp_area)
            px, py, pw, ph = pbox
            pwin = (slice(py, py + ph), slice(px, px + pw))

            on_band = False
            b_ids = band_map[pwin][piece]
            if (b_ids > 0).mean() >= 0.5:
                dom_b = int(np.bincount(b_ids).argmax()) or int(b_ids.max())
                on_band = grp_area >= 1500 or dom_b in narrow_bands

            cy = int(np.clip(round(cand["y"]), 0, rise.shape[0] - 1))
            cx = int(np.clip(round(cand["x"]), 0, rise.shape[1] - 1))
            dark_ctr = rise[cy, cx] < -DARK_CENTRE * rs_n
            if dark_ctr or dark_rim(piece, pbox, maps["bright"], rise, rs_n):
                if dropped is not None:
                    dropped.append({
                        "x": cand["x"],
                        "y": cand["y"],
                        "r": mark_radius(cand),
                        "why": "dark centre" if dark_ctr else "dark rim",
                    })
                continue

            along_edge = (
                edge_zone is not None
                and edge_zone[pwin][piece].mean() >= 0.5
                and cand["elongation"] >= 4
                and max(pw, ph) >= EDGE_GLOW_LENGTH
            )

            cand["split_by"] = clue if len(parts) > 1 else "none"
            fw, fl = fibre_shape(piece) if piece.sum() >= 12 else (1.0, 0.0)
            cand["fibre"] = bool(
                cand["elongation"] >= FIBRE_ELONGATION
                or (fw <= FIBRE_MAX_WIDTH and fl >= FIBRE_ELONGATION * fw)
            )
            cand["line"] = False
            cand["skip"] = bool(edge_spot or on_band or along_edge)
            cand["why_skip"] = (
                "filter edge" if edge_spot
                else "on band" if on_band
                else "paper edge glow" if along_edge
                else ""
            )
            candidates.append(cand)

    # Continuous lines as single candidates, plus wider particles sitting atop them
    for ln in lines:
        lpix = ln & (spot_u8 > 0)
        if not (lpix & core).any():
            continue
        ys, xs = np.nonzero(lpix)
        loc = {
            "x": float(xs.mean()),
            "y": float(ys.mean()),
            "r": int(min(max(np.ptp(xs), np.ptp(ys)) / 2.0 + 6.0, 90)),
        }
        full_box = (0, 0, spot_u8.shape[1], spot_u8.shape[0])
        if encloses_a_hole(lpix) or dark_rim(lpix, full_box, maps["bright"], rise, rs_n):
            if dropped is not None:
                dropped.append({**loc, "why": "line round a dark blotch"})
            continue

        if edge_zone is not None and edge_zone[lpix].mean() >= 0.5:
            k_near = np.ones((4 * EDGE_ZONE + 1, 4 * EDGE_ZONE + 1), dtype=np.uint8)
            near = cv2.dilate(lpix.astype(np.uint8), k_near) > 0
            beside = paper & ~edge_zone & near
            lum = maps["bright"]
            if not beside.any() or np.median(lum[lpix]) < np.median(lum[beside]) + EDGE_GLOW_STEP:
                if dropped is not None:
                    dropped.append({**loc, "why": "paper edge step"})
                continue

        y0, x0 = max(ys.min() - 2, 0), max(xs.min() - 2, 0)
        y1, x1 = min(ys.max() + 3, spot_u8.shape[0]), min(xs.max() + 3, spot_u8.shape[1])
        lbox = (x0, y0, x1 - x0, y1 - y0)
        lcand = measure_spot(lpix[y0:y1, x0:x1], lbox, maps, hsv)
        lcand.update(split_by="none", fibre=True, line=True, skip=False, why_skip="")
        candidates.append(lcand)

        lwin = (slice(y0, y1), slice(x0, x1))
        local = lpix[lwin]
        core_part = local & core[lwin]
        line_w = (
            2.0 * max(float(np.median(thickness_of(core_part)[core_part])), 1.0)
            if core_part.any()
            else 3.0
        )
        k_sz = int(line_w) + 3
        k_sz += 1 - (k_sz % 2)
        opened = cv2.morphologyEx(
            np.clip(rise[lwin], 0.0, None).astype(np.float32),
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)),
        )
        bumps = local & (opened > max(10.0 * rs_n, 2.0 * RISE_MIN))
        n_b, b_lbl, b_stats, _ = cv2.connectedComponentsWithStats(bumps.astype(np.uint8), connectivity=8)
        for bi in range(1, n_b):
            bx, by, bw, bh, barea = b_stats[bi]
            if barea < 8 or (bw + 1) / (bh + 1) > 3 or (bh + 1) / (bw + 1) > 3:
                continue
            bx0, by0 = max(bx - 2, 0), max(by - 2, 0)
            bx1, by1 = min(bx + bw + 2, local.shape[1]), min(by + bh + 2, local.shape[0])
            blob_mask = b_lbl[by0:by1, bx0:bx1] == bi
            bbox = (x0 + bx0, y0 + by0, bx1 - bx0, by1 - by0)
            pcand = measure_spot(blob_mask, bbox, maps, hsv)
            pcand.update(split_by="none", fibre=False, line=False, skip=False, why_skip="")
            candidates.append(pcand)

    return candidates, bands


def mark_radius(cand):
    rad = int(round(max(cand["width"], cand["height"]) / 2.0 + 6.0))
    return min(max(rad, 8), 90)
