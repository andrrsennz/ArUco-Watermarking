import os
import json
import zlib
import math
import cv2
import numpy as np
from reedsolo import RSCodec, ReedSolomonError

OUT = "out"
GEN = os.path.join(OUT, "generated.png")
PHOTO = os.path.join(OUT, "photo.png")
MANIFEST = os.path.join(OUT, "manifest.json")
DEBUG_DIR = os.path.join(OUT, "debug")

# -------------------------
# Utilities
# -------------------------

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def imread(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return img

def load_manifest():
    if not os.path.exists(MANIFEST):
        raise FileNotFoundError(f"Manifest not found at {MANIFEST}")
    with open(MANIFEST, "r", encoding="utf-8") as f:
        return json.load(f)

def to_gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

def normalize_illumination(gray):
    """
    Remove slow lighting gradients and boost local contrast.
    This helps a LOT for scans with shadows/uneven exposure.
    """
    # mild denoise
    g = cv2.GaussianBlur(gray, (3, 3), 0)

    # remove illumination gradient (high-pass)
    bg = cv2.GaussianBlur(g, (0, 0), 21)
    hp = cv2.addWeighted(g, 1.0, bg, -0.85, 128)  # keep in mid-range

    # CLAHE for local contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(10, 10))
    out = clahe.apply(hp.astype(np.uint8))
    return out

def draw_poly(img, pts, color, thickness=2):
    pts = np.asarray(pts, np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], True, color, thickness, cv2.LINE_AA)

# -------------------------
# ArUco warp using CORNERS
# -------------------------

def aruco_detector(dict_name="DICT_4X4_50"):
    aruco = cv2.aruco
    d = getattr(aruco, dict_name)
    dictionary = aruco.getPredefinedDictionary(d)
    params = aruco.DetectorParameters()

    # more robust to blur / scans
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 63
    params.adaptiveThreshWinSizeStep = 10
    params.adaptiveThreshConstant = 7
    params.minCornerDistanceRate = 0.02
    params.minMarkerPerimeterRate = 0.02
    params.maxMarkerPerimeterRate = 6.0
    params.polygonalApproxAccuracyRate = 0.03
    params.minDistanceToBorder = 1
    return aruco.ArucoDetector(dictionary, params)

def detect_aruco_multi(bgr, dict_name, debug_prefix):
    """
    Try multiple preprocess and scales. Return best detection.
    Output: corners(list), ids(np Nx1), used_bgr, used_name, used_scale
    """
    det = aruco_detector(dict_name)

    tries = []
    tries.append(("orig", bgr))

    gray = to_gray(bgr)
    tries.append(("clahe", cv2.cvtColor(normalize_illumination(gray), cv2.COLOR_GRAY2BGR)))

    k = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], np.float32)
    tries.append(("sharp", cv2.filter2D(bgr, -1, k)))

    h, w = bgr.shape[:2]
    tries.append(("top60", bgr[:int(h*0.60), :]))

    scales = [1.0, 1.25, 0.85, 1.5, 0.7]

    best = None
    best_count = -1

    for name, img in tries:
        for s in scales:
            if s != 1.0:
                img_s = cv2.resize(img, (int(img.shape[1]*s), int(img.shape[0]*s)), interpolation=cv2.INTER_AREA)
            else:
                img_s = img

            corners, ids, rejected = det.detectMarkers(img_s)
            count = 0 if ids is None else len(ids)

            if count > best_count:
                best = (corners, ids, img_s, name, s)
                best_count = count

            if count >= 4:
                break
        if best_count >= 4:
            break

    if best is None or best_count <= 0:
        return None

    corners, ids, used, name, s = best

    dbg = used.copy()
    cv2.aruco.drawDetectedMarkers(dbg, corners, ids)
    cv2.imwrite(os.path.join(DEBUG_DIR, f"{debug_prefix}_aruco_detect_{name}_s{s:.2f}.png"), dbg)

    return corners, ids, used, name, s

def warp_photo_to_generated(photo_bgr, mf):
    """
    Uses exact 4 marker CORNERS (not centers) to compute homography.
    This is much more accurate than using centers.
    """
    ensure_dir(DEBUG_DIR)

    ar = mf.get("aruco", {})
    dict_name = ar.get("dict", "DICT_4X4_50")
    ids_need = ar.get("ids", [10, 11, 12, 13])

    det = detect_aruco_multi(photo_bgr, dict_name, "photo")
    if det is None:
        return None, "aruco not found"
    corners_s, ids_s, used_bgr, used_name, scale = det

    # map detected ids -> corners (scaled image coords)
    found = {}
    for c, i in zip(corners_s, ids_s.flatten().tolist()):
        found[int(i)] = c.reshape(4, 2).astype(np.float32)

    # require at least 3, ideally 4
    have = [i for i in ids_need if i in found]
    if len(have) < 3:
        return None, f"aruco found {list(found.keys())} but missing required ids {ids_need}"

    # Build destination from manifest "corners" (absolute in generated coords)
    dst_corners = {}
    if "corners" not in ar:
        return None, "manifest missing aruco.corners"
    for k, pts in ar["corners"].items():
        dst_corners[int(k)] = np.array(pts, dtype=np.float32)

    # We'll compute homography using CORNER correspondences:
    # for each marker id we use all 4 corners (16 points if 4 markers)
    src_pts = []
    dst_pts = []

    # Important: your generator stores marker corners as [TL, TR, BR, BL]
    for mid in have:
        src = found[mid] / float(scale)  # back to full photo coords
        dst = dst_corners[mid]
        # push all 4 corners
        for k in range(4):
            src_pts.append(src[k])
            dst_pts.append(dst[k])

    src_pts = np.array(src_pts, dtype=np.float32)
    dst_pts = np.array(dst_pts, dtype=np.float32)

    H, inl = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
    if H is None:
        return None, "homography failed"

    # Determine output size from generated.png
    gen = imread(GEN)
    hG, wG = gen.shape[:2]

    warped = cv2.warpPerspective(photo_bgr, H, (wG, hG), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    cv2.imwrite(os.path.join(DEBUG_DIR, "photo_warped_to_generated.png"), warped)

    return warped, None

# -------------------------
# Dot scoring + sampling
# -------------------------

def dot_score_map(gray_norm, x0, y0, rows, cols, pitch, dot, bg_pad=3):
    """
    Score each cell by comparing dot ROI vs a background ring around it.
    score = mean(bg) - mean(dot)
    Larger => more likely there is a black dot.
    """
    h, w = gray_norm.shape[:2]
    scores = np.zeros((rows, cols), np.float32)

    # sizes
    d = int(dot)
    p = float(pitch)

    # ring box size slightly larger than dot
    ring = d + 2 * bg_pad

    for r in range(rows):
        cy = int(round(y0 + r * p))
        for c in range(cols):
            cx = int(round(x0 + c * p))

            # dot roi
            x1, y1 = cx, cy
            x2, y2 = cx + d, cy + d

            # bg roi centered at dot roi but bigger (ring box)
            bx1 = cx - bg_pad
            by1 = cy - bg_pad
            bx2 = cx + d + bg_pad
            by2 = cy + d + bg_pad

            if bx1 < 0 or by1 < 0 or bx2 > w or by2 > h:
                scores[r, c] = 0.0
                continue

            dot_roi = gray_norm[y1:y2, x1:x2]
            bg_roi  = gray_norm[by1:by2, bx1:bx2]

            # background ring = bg_roi minus dot_roi region
            if dot_roi.size == 0 or bg_roi.size == 0:
                scores[r, c] = 0.0
                continue

            dot_mean = float(dot_roi.mean())

            # build ring mask
            ring_mask = np.ones((bg_roi.shape[0], bg_roi.shape[1]), np.uint8)
            ring_mask[bg_pad:bg_pad+d, bg_pad:bg_pad+d] = 0
            bg_vals = bg_roi[ring_mask.astype(bool)]
            bg_mean = float(bg_vals.mean()) if bg_vals.size > 0 else float(bg_roi.mean())

            scores[r, c] = bg_mean - dot_mean

    return scores

def candidate_thresholds_from_scores(scores):
    s = scores.flatten()
    s = s[np.isfinite(s)]
    if s.size == 0:
        return [0.0]

    # Use only positive-ish scores to avoid noise around 0
    pos = s[s > 0.5]
    if pos.size < 10:
        # fallback
        qs = np.percentile(s, [70, 80, 85, 90, 92, 94, 96, 98]).tolist()
        return sorted(set([float(x) for x in qs] + [0.0]))

    qs = np.percentile(pos, [5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95, 97, 98, 99]).tolist()

    # also try Otsu on pos (safe)
    mn, mx = float(pos.min()), float(pos.max())
    if mx > mn + 1e-3:
        scaled = ((pos - mn) / (mx - mn) * 255.0).astype(np.uint8).reshape(-1, 1)
        otsu_thr, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        qs.append(mn + (float(otsu_thr) / 255.0) * (mx - mn))

    # unique sorted
    ths = sorted(set(float(x) for x in qs))
    return ths

def scores_to_bits(scores, thr):
    return (scores > float(thr)).astype(np.uint8).flatten()

# -------------------------
# RS + CRC decode
# -------------------------

def decode_bits(bits, mf):
    coded_bytes = int(mf["ecc"]["coded_bytes"])
    nsym = int(mf["ecc"]["nsym"])
    need_bits = coded_bytes * 8

    if bits.size < need_bits:
        return None

    bits = bits[:need_bits].astype(np.uint8)
    b = np.packbits(bits).tobytes()[:coded_bytes]

    rsc = RSCodec(nsym)
    try:
        decoded = bytes(rsc.decode(b)[0])
    except ReedSolomonError:
        return None

    if len(decoded) < 6:
        return None

    ln = int.from_bytes(decoded[:2], "big")
    if len(decoded) < 2 + ln + 4:
        return None

    urlb = decoded[2:2+ln]
    crc = int.from_bytes(decoded[2+ln:2+ln+4], "big")
    calc = zlib.crc32(urlb) & 0xFFFFFFFF
    if crc != calc:
        return None

    try:
        return urlb.decode("utf-8")
    except UnicodeDecodeError:
        return None

# -------------------------
# Calibration search
# -------------------------

def brute_force_decode(bgr, mf, label):
    """
    Robust decode:
    1) Normalize illumination
    2) Coarse->fine search around manifest grid params:
       dx, dy, pitch_scale
    3) For each candidate, compute scores, try threshold candidates, RS+CRC check.
    """
    ensure_dir(DEBUG_DIR)

    grid = mf["grid"]
    rows = int(grid["rows"])
    cols = int(grid["cols"])
    dot = int(grid["dot"])
    pitch0 = float(grid["pitch"])
    x0_0 = float(grid["x0"])
    y0_0 = float(grid["y0"])

    gray = to_gray(bgr)
    gnorm = normalize_illumination(gray)

    # Save normalized view
    cv2.imwrite(os.path.join(DEBUG_DIR, f"{label}_norm.png"), gnorm)

    # search ranges
    # (print/scan drift): allow small pitch scaling and pixel offsets
    dx_range = list(range(-8, 9, 2))   # coarse
    dy_range = list(range(-10, 11, 2))
    pitch_scales = [0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03]

    best_metric = -1e9
    best = None

    # metric: separation between top scores and median (robust)
    def metric_sep(scores):
        s = scores.flatten()
        s = s[np.isfinite(s)]
        if s.size == 0:
            return -1e9
        p50 = float(np.percentile(s, 50))
        p95 = float(np.percentile(s, 95))
        return p95 - p50

    # coarse pass
    for ps in pitch_scales:
        pitch = pitch0 * ps
        for dy in dy_range:
            for dx in dx_range:
                x0 = x0_0 + dx
                y0 = y0_0 + dy
                scores = dot_score_map(gnorm, x0, y0, rows, cols, pitch, dot, bg_pad=3)
                m = metric_sep(scores)
                if m > best_metric:
                    best_metric = m
                    best = (x0, y0, pitch, scores)

    if best is None:
        return None

    x0_b, y0_b, pitch_b, scores_b = best

    # fine refinement around best
    dx_range2 = list(range(-3, 4, 1))
    dy_range2 = list(range(-3, 4, 1))
    pitch_scales2 = [0.995, 1.000, 1.005]

    best_metric2 = best_metric
    best2 = best

    for ps in pitch_scales2:
        pitch = pitch_b * ps
        for dy in dy_range2:
            for dx in dx_range2:
                x0 = x0_b + dx
                y0 = y0_b + dy
                scores = dot_score_map(gnorm, x0, y0, rows, cols, pitch, dot, bg_pad=3)
                m = metric_sep(scores)
                if m > best_metric2:
                    best_metric2 = m
                    best2 = (x0, y0, pitch, scores)

    x0, y0, pitch, scores = best2

    # thresholds to try
    ths = candidate_thresholds_from_scores(scores)

    # Also include a few fixed thresholds derived from percentiles (often helps)
    flat = scores.flatten()
    flat = flat[np.isfinite(flat)]
    if flat.size > 0:
        for q in [85, 90, 92, 94, 96, 97, 98]:
            ths.append(float(np.percentile(flat, q)))
    ths = sorted(set(float(t) for t in ths))

    # Try decode
    for thr in ths:
        bits = scores_to_bits(scores, thr)
        msg = decode_bits(bits, mf)
        if msg:
            # save overlay for success
            overlay = cv2.cvtColor(gnorm, cv2.COLOR_GRAY2BGR)
            for r in range(rows):
                for c in range(cols):
                    cx = int(round(x0 + c * pitch))
                    cy = int(round(y0 + r * pitch))
                    # draw cell box
                    cv2.rectangle(overlay, (cx, cy), (cx+dot, cy+dot), (0, 255, 0), 1)
                    if scores[r, c] > thr:
                        cv2.rectangle(overlay, (cx, cy), (cx+dot, cy+dot), (0, 0, 255), 1)

            cv2.imwrite(os.path.join(DEBUG_DIR, f"{label}_SUCCESS_overlay.png"), overlay)

            with open(os.path.join(DEBUG_DIR, f"{label}_SUCCESS_scores.txt"), "w", encoding="utf-8") as f:
                f.write(f"SUCCESS metric={best_metric2:.4f} x0={x0:.2f} y0={y0:.2f} pitch={pitch:.4f} thr={thr:.4f}\n")
                f.write(f"url={msg}\n")

            return msg

    # Save best overlay even if fail
    overlay = cv2.cvtColor(gnorm, cv2.COLOR_GRAY2BGR)
    # choose a reasonable display threshold for overlay
    thr_disp = float(np.percentile(scores.flatten(), 92)) if scores.size else 0.0
    for r in range(rows):
        for c in range(cols):
            cx = int(round(x0 + c * pitch))
            cy = int(round(y0 + r * pitch))
            cv2.rectangle(overlay, (cx, cy), (cx+dot, cy+dot), (0, 255, 0), 1)
            if scores[r, c] > thr_disp:
                cv2.rectangle(overlay, (cx, cy), (cx+dot, cy+dot), (0, 0, 255), 1)

    cv2.imwrite(os.path.join(DEBUG_DIR, f"{label}_BEST_overlay.png"), overlay)

    # write scores summary
    s = scores.flatten()
    s = s[np.isfinite(s)]
    with open(os.path.join(DEBUG_DIR, f"{label}_BEST_scores.txt"), "w", encoding="utf-8") as f:
        if s.size:
            f.write(f"BEST metric={best_metric2:.4f} x0={x0:.2f} y0={y0:.2f} pitch={pitch:.4f}\n")
            f.write(f"score_min={float(s.min()):.4f}\n")
            f.write(f"score_p05={float(np.percentile(s,5)):.4f}\n")
            f.write(f"score_p50={float(np.percentile(s,50)):.4f}\n")
            f.write(f"score_p95={float(np.percentile(s,95)):.4f}\n")
            f.write(f"score_max={float(s.max()):.4f}\n")
        else:
            f.write("no valid scores\n")

    return None

# -------------------------
# Main
# -------------------------

def main():
    ensure_dir(DEBUG_DIR)
    mf = load_manifest()

    # 1) Decode generated directly (should always succeed)
    gen = imread(GEN)
    msg_g = brute_force_decode(gen, mf, label="generated")
    if msg_g:
        print(f"DECODED FROM GENERATED ({GEN}): {msg_g}")
    else:
        print(f"DECODED FROM GENERATED ({GEN}): FAILED — check {DEBUG_DIR} for overlays/scores")
        return

    # 2) Decode photo (warp then decode)
    if not os.path.exists(PHOTO):
        print(f"NO PHOTO at {PHOTO}")
        return

    photo = imread(PHOTO)
    warped, err = warp_photo_to_generated(photo, mf)
    if warped is None:
        print(f"DECODED FROM PHOTO ({PHOTO}): FAILED: warp failed ({err})")
        return

    msg_p = brute_force_decode(warped, mf, label="photo_warped")
    if msg_p:
        print(f"DECODED FROM PHOTO ({PHOTO}): {msg_p}")
    else:
        print(f"DECODED FROM PHOTO ({PHOTO}): FAILED (RS/CRC) — see {DEBUG_DIR} for overlays/scores")

if __name__ == "__main__":
    main()
