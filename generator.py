import os, json, uuid, zlib
from PIL import Image
import numpy as np
import cv2
from reedsolo import RSCodec

ASSETS = "assets"
OUT = "out"
TEMPLATE = os.path.join(ASSETS, "template.png")
OUT_IMG = os.path.join(OUT, "generated.png")
MANIFEST = os.path.join(OUT, "manifest.json")

URL_PREFIX = "https://v.example/x/"

# ====== PRINT/PHOTO FRIENDLY ======
ROWS = 4                  # you asked 3-4 rows -> 4 rows
DOT = 9                   # px square (BIG)
PITCH = 18                # px center-to-center (WIDE to prevent merging)
BLACK = (0, 0, 0)

# Put band at top, not on extreme edge
TOP_Y = 35                # px from top
BAND_H = (ROWS - 1) * PITCH + DOT + 80   # includes ArUco height padding
LEFT_PAD = 90             # keep away from left edge
RIGHT_PAD = 90            # keep away from right edge

# ArUco markers
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
ARUCO_SIZE = 70           # px marker (enough to detect in photos)
ARUCO_IDS = [10, 11, 12, 13]  # TL, TR, BL, BR

# ECC
NSYM = 24                 # Reed-Solomon parity bytes (more = more robust)


def ensure_dirs():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(ASSETS, exist_ok=True)


def make_payload(url: str) -> bytes:
    b = url.encode("utf-8")
    ln = len(b)
    crc = zlib.crc32(b) & 0xFFFFFFFF
    return ln.to_bytes(2, "big") + b + crc.to_bytes(4, "big")


def encode_rs(data: bytes) -> bytes:
    rsc = RSCodec(NSYM)
    return bytes(rsc.encode(data))  # data + parity


def bytes_to_bits(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    bits = np.unpackbits(arr)  # MSB first
    return bits.astype(np.uint8)


def bits_to_bytes(bits: np.ndarray) -> bytes:
    bits = bits.astype(np.uint8)
    if len(bits) % 8 != 0:
        bits = np.pad(bits, (0, 8 - (len(bits) % 8)))
    b = np.packbits(bits).tobytes()
    return b


def make_aruco_marker(marker_id: int, size: int) -> np.ndarray:
    img = cv2.aruco.generateImageMarker(ARUCO_DICT, marker_id, size)
    return img


def main():
    ensure_dirs()
    if not os.path.exists(TEMPLATE):
        raise FileNotFoundError(f"Missing {TEMPLATE}")

    base = Image.open(TEMPLATE).convert("RGB")
    W, H = base.size
    base_np = np.array(base)

    # Create URL
    token = uuid.uuid4().hex[:8]
    url = f"{URL_PREFIX}{token}"
    print("Embedded URL:", url)

    # ECC encode
    payload = make_payload(url)
    coded = encode_rs(payload)
    bits = bytes_to_bits(coded)

    # Compute band rect
    x0 = LEFT_PAD
    x1 = W - RIGHT_PAD
    bw = x1 - x0
    y0 = TOP_Y
    bh = BAND_H
    if y0 + bh >= H:
        raise RuntimeError("Template too short for top band. Use larger template or reduce BAND_H.")

    # Reserve area for ArUco corners
    # We'll warp using these corners later, so their positions must be known.
    # Place markers at band corners.
    # Coordinates are top-left of the marker image
    tl = (x0, y0)
    tr = (x0 + bw - ARUCO_SIZE, y0)
    bl = (x0, y0 + bh - ARUCO_SIZE)
    br = (x0 + bw - ARUCO_SIZE, y0 + bh - ARUCO_SIZE)

    # Helper to generate the 4 corners [TL, TR, BR, BL] for a given top-left pos
    def get_marker_corners(pos_tl, size):
        px, py = pos_tl
        return [
            [px, py],             # TL
            [px + size, py],      # TR
            [px + size, py + size], # BR
            [px, py + size]       # BL
        ]

    # Calculate corners for manifest (to be used by verifier for homography)
    corners_10 = get_marker_corners(tl, ARUCO_SIZE)
    corners_11 = get_marker_corners(tr, ARUCO_SIZE)
    corners_12 = get_marker_corners(bl, ARUCO_SIZE)
    corners_13 = get_marker_corners(br, ARUCO_SIZE)

    # Dot grid starts inside band, away from markers
    inner_x0 = x0 + ARUCO_SIZE + 25
    inner_x1 = x0 + bw - (ARUCO_SIZE + 25)
    inner_y0 = y0 + 25
    inner_y1 = y0 + bh - 25

    cols = (inner_x1 - inner_x0) // PITCH
    if cols <= 10:
        raise RuntimeError("Not enough width for dots. Increase template width or reduce pads.")

    capacity = ROWS * cols
    if len(bits) > capacity:
        raise RuntimeError(
            f"Not enough capacity for 4 rows: need {len(bits)} cells, have {capacity}. "
            f"Increase template width, reduce payload, or use 5 rows."
        )

    # Create an overlay copy
    out = base_np.copy()

    # Draw ArUco markers (black on white)
    # Using the positions defined above
    for (pos, mid) in [(tl, ARUCO_IDS[0]), (tr, ARUCO_IDS[1]), (bl, ARUCO_IDS[2]), (br, ARUCO_IDS[3])]:
        m = make_aruco_marker(mid, ARUCO_SIZE)
        mx, my = pos
        out[my:my+ARUCO_SIZE, mx:mx+ARUCO_SIZE, :] = np.stack([m, m, m], axis=-1)

    # Draw dot bits row-major
    idx = 0
    for r in range(ROWS):
        cy = inner_y0 + r * PITCH
        for c in range(cols):
            if idx >= len(bits):
                break
            if bits[idx] == 1:
                cx = inner_x0 + c * PITCH
                out[cy:cy+DOT, cx:cx+DOT, :] = BLACK
            idx += 1
        if idx >= len(bits):
            break

    Image.fromarray(out).save(OUT_IMG)

    manifest = {
        "url": url,
        "band": {"x0": int(x0), "y0": int(y0), "w": int(bw), "h": int(bh)},
        # UPDATED: Add full corner info
        "aruco": {
            "dict": "DICT_4X4_50",
            "ids": ARUCO_IDS, 
            "size": ARUCO_SIZE,
            "corners": {
                str(ARUCO_IDS[0]): corners_10,
                str(ARUCO_IDS[1]): corners_11,
                str(ARUCO_IDS[2]): corners_12,
                str(ARUCO_IDS[3]): corners_13,
            }
        },
        # UPDATED: Explicitly named 'grid' block for verifier compatibility
        "grid": {
            "rows": ROWS, 
            "cols": int(cols), 
            "dot": DOT, 
            "pitch": PITCH,
            "x0": int(inner_x0), 
            "y0": int(inner_y0)
        },
        "ecc": {"nsym": NSYM, "coded_bytes": len(coded), "payload_bytes": len(payload)}
    }
    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)

    print("Saved:", OUT_IMG)
    print("Saved manifest:", MANIFEST)
    print(f"Bits={len(bits)} Capacity={capacity} (rows={ROWS}, cols={cols})")


if __name__ == "__main__":
    main()