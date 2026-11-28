#!/usr/bin/env python3
"""
pcb_inspect.py - PCB fault inspection using an ESP32-CAM over USB serial (run on your computer)

What it does
  1. Takes a photo from the ESP32-CAM through the serial port (or reads a photo file you give it).
  2. FINDS THE BOARD AUTOMATICALLY (outline detection), cuts it out and straightens it,
     whatever its position or rotation in the photo (0 / 90 / 180 / 270 degrees or anything between).
     Works for light boards too, and for boards lying on a bright light panel: the board is
     picked out from the panel (the panel's own border is NOT mistaken for the board).
  3. Flattens uneven lighting, boosts contrast and extracts the edges of the traces.
  4. Aligns the board to the saved reference of a good board (the correct way round is
     found by trying every possible orientation and keeping the one that matches best).
  5. Compares the trace edges with the reference:
        MISSING = edges that are in the reference but gone in the test board
                  (cracks, cut or missing traces)
        EXTRA   = edges that are in the test board but not in the reference
                  (shorts, extra copper, spurs)
  6. Saves an image with every defect marked, and prints PASS or FAIL.

Usage
  python pcb_inspect.py reference                 photo of a GOOD board -> saved as the reference
  python pcb_inspect.py inspect                   photo of the board under test -> compare
  python pcb_inspect.py inspect --file test.jpg   use an existing photo instead of the camera
  python pcb_inspect.py reference --file ref.jpg  use an existing photo as the reference

Useful options
  --port COM3           serial port of the camera, e.g. COM3 or /dev/ttyUSB0 (remembered)
  --baud 921600         serial speed, must match BAUD_RATE in pcb_cam.ino (remembered)
  --manual              reference only: drag the board box by hand instead of auto-detecting
  --roi X,Y,W,H         board area in the photo (skips auto-detection; for tricky backgrounds)
  --debug               also save the edge-map image AND an image of every board candidate that
                        the detector considered (pcb_data/.../detect_candidates*.png)
  --no-open             do not open the result image automatically

Tips for reliable automatic detection
  - Check the green outline in pcb_data/reference_detect.png after every reference step: it must
    follow the BOARD edge (not the edge of a light panel or box around it).
  - The board must differ in colour or brightness from what is directly around it. A light board
    on a bright panel works as long as the board has some tint (yellow/green/blue...) or is a
    little darker than the panel.
  - Keep the camera distance fixed, so the board always has the same size in the photo.
  - The whole board (all four edges) must be inside the photo.
  - If a big rectangular feature INSIDE the board is picked instead of the board, set
    "prefer_inner" to false in pcb_config.json (or use --roi).

Install once:   pip install opencv-python numpy pyserial
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "pcb_data"
CONFIG_PATH = HERE / "pcb_config.json"

# Pixel values below are for a 1600-pixel-wide photo (UXGA). They are scaled
# automatically for bigger photos (QXGA, QSXGA).
DEFAULTS = {
    "port": "COM3",             # serial port of the camera (Linux: /dev/ttyUSB0, Mac: /dev/cu.usbserial-xxxx)
    "baud": 921600,             # must match BAUD_RATE in pcb_cam.ino
    "size": "UXGA",             # VGA, SVGA, XGA, SXGA, UXGA, QXGA, QSXGA
    "quality": 10,              # JPEG quality number (lower = better)

    "board_min_frac": 0.03,     # the board must cover at least this fraction of the photo ...
    "board_max_frac": 0.95,     # ... and at most this fraction (anything else is not the board)
    "prefer_inner": True,       # if a board-shaped outline lies INSIDE another one (the board on a
                                # light panel / in a box / on a sheet of paper), take the inner one
    "inner_min_ratio": 0.15,    # ... but only if it covers at least this fraction of the outer one
    "backlight": False,         # true / false / "auto": backlight mode assumes a DARK board in front
                                # of a bright light (dark silhouette). Leave it false for light
                                # boards or boards that sit on a light panel.
    "backlight_min_bg": 170,    # background brightness (0-255) needed to count as backlit
    "board_inset_px": 6,        # cut this many pixels inside the detected board edge (the glowing /
                                # blurred rim of a backlit board is not useful for comparing traces)
    "denoise": 1.4,             # smoothing applied to every photo first (removes camera noise)
    "light_sigma": 40,          # blur size used to flatten uneven lighting
    "clahe_clip": 1.0,          # contrast boost strength (higher also boosts noise)
    "blur": 5,                  # smoothing before edge detection (pixels, odd)
    "edge_strength": 0.20,      # an edge counts if it is at least this fraction as strong as the
                                # strongest edges in the picture (0.1 - 0.6). Adapts to photo size,
                                # sharpness and brightness. Higher = ignores paper/board texture
                                # better but may miss faint cracks; lower = more sensitive.
    "tolerance_px": 3,          # edges closer than this count as "the same edge"
    "merge_px": 14,             # defect fragments closer than this form one defect
    "min_contrast": 12,         # a defect must change the brightness by at least this much (0-255)
    "min_defect_px": 14,        # smallest defect (edge pixels) worth reporting
    "traces_brighter": "auto",  # "auto", true or false: are the traces lighter than the background?
                                # ("auto" works it out from the reference photo)
    "border_px": 40,            # ignore this strip around the board edge (edges are unreliable there)
}

MISSING_COLOR = (0, 0, 255)     # red  (BGR)
EXTRA_COLOR = (255, 160, 0)     # blue-ish

FRAME_MAGIC = b"PCB1"
FRAME_HEADER_LEN = 12           # magic(4) + length(4) + width(2) + height(2)


# ------------------------------------------------------------------ config
def load_config():
    cfg = dict(DEFAULTS)
    if CONFIG_PATH.exists():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text()))
        except Exception as e:
            print(f"Warning: could not read {CONFIG_PATH.name} ({e}); using defaults.")
    return cfg


def save_config(cfg):
    # Save only what is yours (camera) and any setting you changed, so that
    # improved defaults in a newer version of this program are not overridden by stale copies.
    keep = {k: v for k, v in cfg.items()
            if k in ("port", "baud", "size", "quality") or v != DEFAULTS.get(k)}
    keep = {k: v for k, v in keep.items() if k in DEFAULTS}
    CONFIG_PATH.write_text(json.dumps(keep, indent=2))


# ------------------------------------------------------------------ camera (serial)
class FrameError(Exception):
    pass


def open_camera(cfg):
    """Open the serial port and wait until the ESP32-CAM answers."""
    import serial            # imported here so that --file works without pyserial installed
    ser = serial.Serial()
    ser.port = cfg["port"]
    ser.baudrate = int(cfg["baud"])
    ser.timeout = 0.5
    ser.dtr = False          # avoid resetting the board when the port is opened (where possible)
    ser.rts = False
    try:
        ser.open()
    except serial.SerialException as e:
        sys.exit(f"Could not open serial port {cfg['port']}: {e}\n"
                 f"Check the port name (use --port), the cable, and that no Serial Monitor is open.")
    # The board may still be booting (a camera self-test runs at start-up), so ask a few times.
    for _ in range(12):
        ser.reset_input_buffer()
        ser.write(b"PING\n")
        end = time.time() + 0.7
        while time.time() < end:
            if ser.readline().strip() == b"#PONG":
                return ser
    ser.close()
    sys.exit(f"The camera on {cfg['port']} did not answer.\n"
             f"Check: GPIO0 jumper removed and board reset, baud rate {cfg['baud']} matches "
             f"BAUD_RATE in pcb_cam.ino, TX/RX wires, and power.")


def read_frame(ser, stall_timeout=10.0):
    """Read one frame from the camera. Returns (jpeg_bytes, width, height).
    Text lines starting with '#' that arrive before the frame are printed."""
    buf = bytearray()
    last = time.time()
    while time.time() - last < stall_timeout:
        chunk = ser.read(max(1, ser.in_waiting))
        if not chunk:
            continue
        last = time.time()
        buf += chunk
        i = buf.find(FRAME_MAGIC)
        if i < 0:
            if len(buf) > 4096:                    # garbage: keep only a possible partial magic
                text = bytes(buf[:-3])
                del buf[:-3]
                _show_text(text)
            continue
        if len(buf) < i + FRAME_HEADER_LEN:
            continue
        n, w, h = struct.unpack_from("<IHH", buf, i + 4)
        if n == 0:
            _show_text(bytes(buf[:i]))
            raise FrameError("the camera reported that the capture failed")
        if n > 20_000_000:                         # not a real header; skip this magic and resync
            del buf[:i + 4]
            continue
        if len(buf) < i + FRAME_HEADER_LEN + n + 4:
            continue
        _show_text(bytes(buf[:i]))
        start = i + FRAME_HEADER_LEN
        payload = bytes(buf[start:start + n])
        (crc,) = struct.unpack_from("<I", buf, start + n)
        if zlib.crc32(payload) != crc:
            raise FrameError("CRC mismatch (data damaged on the way; try a lower baud rate or a better cable)")
        return payload, w, h
    raise FrameError("timed out waiting for the camera")


def _show_text(raw):
    for line in raw.decode("ascii", errors="ignore").splitlines():
        line = line.strip()
        if line.startswith("#") and line != "#PONG":
            print(f"  camera: {line[1:].strip()}")


def capture(cfg):
    """Ask the ESP32-CAM for a photo over serial. Returns (image, path)."""
    print(f"Taking photo from {cfg['port']} @ {cfg['baud']} baud ({cfg['size']}) ...")
    ser = open_camera(cfg)
    problem = ""
    try:
        for attempt in range(1, 4):
            try:
                t0 = time.time()
                ser.reset_input_buffer()
                ser.write(f"CAP {cfg['size']} {cfg['quality']}\n".encode("ascii"))
                jpeg, w, h = read_frame(ser)
                img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise FrameError("the photo arrived damaged (try a higher quality number)")
                folder = DATA / "captures"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"photo_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                path.write_bytes(jpeg)
                print(f"  got {len(jpeg) // 1024} KB ({w}x{h}) in {time.time() - t0:.1f} s -> {path.name}")
                return img, path
            except FrameError as e:
                problem = str(e)
                print(f"  attempt {attempt} failed: {problem}")
                time.sleep(1)
    finally:
        ser.close()
    sys.exit(f"Could not get a photo from the camera. Check the port ({cfg['port']}), baud rate and power.\n"
             f"Last problem: {problem}")


def get_photo(args, cfg):
    if args.file:
        img = cv2.imread(args.file, cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"Could not read the image file: {args.file}")
        return img, Path(args.file)
    return capture(cfg)


# ------------------------------------------------------------------ helpers
def odd(n):
    n = max(1, int(round(n)))
    return n if n % 2 == 1 else n + 1


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def parse_roi(text):
    try:
        v = [int(float(p)) for p in text.split(",")]
        if len(v) != 4:
            raise ValueError
        return v
    except ValueError:
        sys.exit("--roi must look like  X,Y,W,H  (four numbers separated by commas)")


def box_to_quad(roi):
    x, y, w, h = roi
    return np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])


def pick_roi(img):
    """Let the user drag a rectangle around the board (manual fallback)."""
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("No display available for the selection window. You can pass --roi X,Y,W,H instead.")
        return None
    h, w = img.shape[:2]
    k = min(1.0, 1200 / w, 800 / h)
    small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    print("A window will open. Drag a box around the PCB, press ENTER to confirm.")
    print("(Press C to cancel.)")
    try:
        x, y, rw, rh = cv2.selectROI("Select the PCB area, then press ENTER", small, showCrosshair=False)
        cv2.destroyAllWindows()
    except cv2.error:
        print("Could not open a window here. You can use --roi X,Y,W,H instead.")
        return None
    if rw == 0 or rh == 0:
        return None
    return [int(x / k), int(y / k), int(rw / k), int(rh / k)]


def open_file(path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))                       # noqa
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


# ------------------------------------------------------------------ board detection
def order_quad(pts):
    """Order 4 corners clockwise (as seen on screen), starting with the corner whose outgoing
    edge is the most horizontal one, so a board that is nearly upright comes out upright."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    best, best_a = 0, 1e9
    for k in range(4):
        d = pts[(k + 1) % 4] - pts[k]
        a = abs(np.degrees(np.arctan2(d[1], d[0])))
        if a < best_a:
            best, best_a = k, a
    return np.roll(pts, -best, axis=0)


def quad_sides(q):
    """(width, height) of a quad ordered as top-left, top-right, bottom-right, bottom-left."""
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2.0
    h = (np.linalg.norm(q[2] - q[1]) + np.linalg.norm(q[3] - q[0])) / 2.0
    return float(w), float(h)


def rectify(img, quad, W, H):
    """Cut the board out of the photo and straighten it to a W x H picture.
    Returns (picture, 3x3 matrix photo -> picture)."""
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(np.float32(quad), dst)
    out = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, M


def _board_masks(img, k):
    """Many different 'what is board and what is background' guesses (thresholds on brightness,
    colourfulness, green-red, blue-yellow, distance from the photo rim, and colour clusters).
    Every blob in every guess is scored later, and the most board-like outline wins.
    The colour clusters are what separate a tinted light board from a pale, bright panel."""
    small = cv2.GaussianBlur(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (5, 5), 0)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    labf = lab.astype(np.float32)
    masks = []

    def otsu_both(ch):
        _, m = cv2.threshold(ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        masks.append(m)
        masks.append(cv2.bitwise_not(m))

    otsu_both(gray)                     # board lighter or darker than the background
    otsu_both(hsv[:, :, 1])             # board more or less colourful than the background
    otsu_both(lab[:, :, 1])             # green <-> red axis
    otsu_both(lab[:, :, 2])             # blue <-> yellow axis (a yellow-green board on a white-blue panel)

    # Colour distance from the background, where "background" = the colour of the photo's rim.
    h, w = gray.shape
    t = max(3, int(0.03 * min(h, w)))
    rim = np.concatenate([labf[:t].reshape(-1, 3), labf[-t:].reshape(-1, 3),
                          labf[:, :t].reshape(-1, 3), labf[:, -t:].reshape(-1, 3)])
    bg = np.median(rim, axis=0)
    dist = np.linalg.norm(labf - bg, axis=2)
    dist8 = np.clip(dist * 255.0 / max(1.0, float(dist.max())), 0, 255).astype(np.uint8)
    _, m = cv2.threshold(dist8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(m)

    # Colour clusters (k-means in Lab, fixed seed so the result is repeatable). Each cluster
    # is one guess: e.g. dark surroundings / pale panel / tinted board / dark traces.
    feat = labf.copy()
    feat[:, :, 0] *= 0.6                # brightness counts a bit less than colour
    pix = feat.reshape(-1, 3)
    rng = np.random.RandomState(0)
    sample = pix[rng.choice(len(pix), min(30000, len(pix)), replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    for K in (3, 4, 5):
        cv2.setRNGSeed(0)
        _, _, centers = cv2.kmeans(sample, K, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        d = np.stack([((pix - c) ** 2).sum(axis=1) for c in centers], axis=1)
        idx = d.argmin(axis=1).reshape(h, w)
        for j in range(K):
            masks.append(((idx == j) * 255).astype(np.uint8))
    return masks


def _intersect_sides(a, b):
    """Corner where two fitted lines (vx, vy, x0, y0) cross, or None if they are parallel."""
    A = np.array([[a[0], -b[0]], [a[1], -b[1]]], np.float64)
    if abs(np.linalg.det(A)) < 1e-3:
        return None
    t = np.linalg.solve(A, np.array([b[2] - a[2], b[3] - a[3]], np.float64))[0]
    return np.array([a[2] + t * a[0], a[3] + t * a[1]], np.float32)


def refine_quad(pts, box):
    """Sharpen a rough rectangle: fit a straight line to the outline points along each side
    and use where neighbouring lines cross as the corners. Notches, tabs and slots are ignored."""
    box = order_quad(box)
    pts = np.asarray(pts, np.float32)
    lines = []
    for i in range(4):
        p, q = box[i], box[(i + 1) % 4]
        d = q - p
        L = float(np.linalg.norm(d))
        if L < 1:
            return box
        d = d / L
        n = np.array([-d[1], d[0]], np.float32)
        rel = pts - p
        along, dist = rel @ d, np.abs(rel @ n)
        sel = (dist < max(3.0, 0.02 * L)) & (along > 0.1 * L) & (along < 0.9 * L)
        if np.count_nonzero(sel) < 10:
            lines.append(None)
            continue
        vx, vy, x0, y0 = cv2.fitLine(pts[sel], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((float(vx), float(vy), float(x0), float(y0)))
    out = box.copy()
    limit = 0.05 * max(np.linalg.norm(box[1] - box[0]), np.linalg.norm(box[2] - box[1]))
    for i in range(4):
        a, b = lines[(i - 1) % 4], lines[i]          # corner i joins side i-1 and side i
        if a is None or b is None:
            continue
        pt = _intersect_sides(a, b)
        if pt is not None and np.linalg.norm(pt - box[i]) < limit:
            out[i] = pt
    return out


def inset_quad(q, px):
    """Move every side of a (roughly rectangular) quad inwards by about px pixels."""
    q = np.asarray(q, np.float32)
    c = q.mean(axis=0)
    out = []
    for p in q:
        d = c - p
        out.append(p + d / max(1e-6, float(np.linalg.norm(d))) * px * 1.414)
    return np.float32(out)


def _detect_backlit(img, cfg, ref_dims=None):
    """Dark board in front of a bright light: the board is a dark silhouette on a white background.
    Only used when cfg["backlight"] is true or "auto" (it is OFF by default, because it cannot
    work for a light board). Returns (quad, score, 'backlight') or None."""
    H, W = img.shape[:2]
    k = min(1.0, 1600.0 / max(H, W))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if k < 1.0:
        g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    mh, mw = g.shape
    thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = g <= thr
    if not dark.any() or dark.all():
        return None
    fg, bg = float(g[dark].mean()), float(g[~dark].mean())
    if bg < cfg["backlight_min_bg"] or bg - fg < 40:
        return None                                  # not a bright background / not enough contrast
    # Cut half-way between board and background brightness: the same place for every photo,
    # whatever the exact exposure, so the outline does not wander between shots.
    mask = (g <= (fg + bg) / 2.0).astype(np.uint8) * 255
    ks = odd(0.004 * max(mh, mw))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    frac = cv2.contourArea(c) / float(mh * mw)
    if frac < cfg["board_min_frac"] or frac > cfg["board_max_frac"]:
        return None
    hull = cv2.convexHull(c)
    rect = cv2.minAreaRect(hull)
    ra = rect[1][0] * rect[1][1]
    if ra < 1:
        return None
    score = min(1.0, cv2.contourArea(hull) / ra)
    x, y, bw, bh = cv2.boundingRect(c)
    if x <= 1 or y <= 1 or x + bw >= mw - 1 or y + bh >= mh - 1:
        score *= 0.5
    if ref_dims:
        a, b = sorted(rect[1], reverse=True)
        A, B = sorted((k * ref_dims[0], k * ref_dims[1]), reverse=True)
        score *= float(np.exp(-3.0 * (abs(np.log(a / A)) + abs(np.log(b / max(B, 1e-6))))))
    if score < 0.55:
        return None
    quad = refine_quad(c.reshape(-1, 2), cv2.boxPoints(rect)) / k
    return order_quad(quad), float(score), "backlight"


def _collect_candidates(masks, cfg, k, ref_dims):
    """Turn every blob of every mask guess into a scored board candidate."""
    mh, mw = masks[0].shape
    kern_size = odd(0.015 * max(mh, mw))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kern_size, kern_size))
    cands = []
    for mi, m in enumerate(masks):
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kern)       # fill small gaps (silkscreen, holes, traces)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kern)        # remove thin stuff (wires, shadows)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]
        for c in cnts:
            area = cv2.contourArea(c)
            frac = area / float(mh * mw)
            if frac < cfg["board_min_frac"] or frac > cfg["board_max_frac"]:
                continue
            hull = cv2.convexHull(c)
            rect = cv2.minAreaRect(hull)
            ra = rect[1][0] * rect[1][1]
            if ra < 1:
                continue
            score = min(1.0, area / ra)                      # how completely the blob fills its rectangle
            x, y, bw, bh = cv2.boundingRect(c)
            if x <= 1 or y <= 1 or x + bw >= mw - 1 or y + bh >= mh - 1:
                score *= 0.5                                 # touches the photo edge: probably cut off
            if ref_dims:
                a, b = sorted(rect[1], reverse=True)
                A, B = sorted((k * ref_dims[0], k * ref_dims[1]), reverse=True)
                score *= float(np.exp(-3.0 * (abs(np.log(a / A)) + abs(np.log(b / max(B, 1e-6))))))
            cands.append({"score": float(score), "area": float(area), "mask": mi,
                          "box": cv2.boxPoints(rect), "hull": hull, "pts": c.reshape(-1, 2)})
    return cands


def _box_inside(box, hull, tol=3.0):
    """True if all four corners of `box` lie inside the convex outline `hull` (within tol px)."""
    for p in box:
        if cv2.pointPolygonTest(hull, (float(p[0]), float(p[1])), True) < -tol:
            return False
    return True


def detect_board(img, cfg, ref_dims=None, debug=None):
    """Find the board outline in a photo.
    Returns (quad, score, mode). quad = 4 corners (photo pixels, ordered clockwise from the
    most upright corner) or None when nothing board-like was found. mode says which method won.
    ref_dims = (width, height) of the reference board; if given, outlines of that size are preferred.
    debug = an empty dict; if given it is filled with every candidate (see draw_candidates).

    How it works: many colour / brightness guesses are made (see _board_masks), each blob is scored
    by how rectangular it is, and when one outline lies INSIDE another (a board on a bright panel,
    in a box, on a sheet of paper) the inner one is taken, because the outer one is the panel."""
    mode = cfg.get("backlight", False)
    if mode is True or (isinstance(mode, str) and mode.lower() == "auto"):
        r = _detect_backlit(img, cfg, ref_dims)
        if r is not None:
            return r
        if mode is True:
            return None, 0.0, None

    H, W = img.shape[:2]
    k = min(1.0, 1000.0 / max(H, W))
    masks = _board_masks(img, k)
    cands = _collect_candidates(masks, cfg, k, ref_dims)
    if debug is not None:
        debug.update({"cands": cands, "k": k, "chosen": None})
    if not cands:
        return None, 0.0, None
    best = max(cands, key=lambda c: c["score"])
    if best["score"] < 0.55:
        return None, best["score"], None

    chosen = best
    if cfg.get("prefer_inner", True) and not ref_dims:
        floor = max(0.75, best["score"] - 0.2)
        ratio = float(cfg.get("inner_min_ratio", 0.15))
        for _ in range(3):                                   # allow panel > sheet > board nesting
            inner = [c for c in cands
                     if c is not chosen and c["score"] >= floor
                     and ratio * chosen["area"] <= c["area"] <= 0.85 * chosen["area"]
                     and _box_inside(c["box"], chosen["hull"])]
            if not inner:
                break
            chosen = max(inner, key=lambda c: (round(c["score"], 2), c["area"]))
    if debug is not None:
        debug["chosen"] = chosen

    quad = refine_quad(chosen["pts"] / k, chosen["box"] / k)
    how = "outline" if chosen is best else "outline-in-panel"
    return order_quad(quad), float(chosen["score"]), how


def draw_candidates(img, debug):
    """Photo with every candidate outline the detector considered (thin, orange) and the one it
    picked (thick, green). Use it to see why the wrong thing was picked."""
    out = img.copy()
    if not debug or "cands" not in debug:
        return out
    k = debug["k"]
    t = max(2, out.shape[1] // 500)
    seen = set()
    for c in sorted(debug["cands"], key=lambda c: c["score"]):
        key = tuple(np.round(c["box"].mean(axis=0) / 10).astype(int)) + (int(c["area"] / 5000),)
        if key in seen:
            continue
        seen.add(key)
        q = np.int32(np.round(c["box"] / k))
        cv2.polylines(out, [q], True, (0, 160, 255), t, cv2.LINE_AA)
        p = tuple(int(v) for v in q[0])
        cv2.putText(out, f"{c['score']:.2f}", (p[0] + 4, p[1] + 4 + 20 * t), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.5, out.shape[1] / 1600 * 0.6), (0, 200, 255), max(1, t - 1), cv2.LINE_AA)
    ch = debug.get("chosen")
    if ch is not None:
        cv2.polylines(out, [np.int32(np.round(ch["box"] / k))], True, (0, 255, 0), t * 2, cv2.LINE_AA)
    return out


def draw_detection(img, quad, label):
    """Photo with the found board outline drawn on it (corner 1 = reference 'top-left')."""
    out = img.copy()
    t = max(2, out.shape[1] // 400)
    q = np.int32(np.round(quad))
    cv2.polylines(out, [q], True, (0, 255, 0), t, cv2.LINE_AA)
    cv2.arrowedLine(out, tuple(q[0]), tuple(q[1]), (0, 200, 255), t, cv2.LINE_AA, tipLength=0.04)
    cv2.circle(out, tuple(q[0]), t * 3, (0, 0, 255), -1)
    cv2.putText(out, label, (20, 20 + int(out.shape[1] / 1600 * 30)), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.7, out.shape[1] / 1600 * 0.9), (0, 255, 0), t, cv2.LINE_AA)
    return out


# ------------------------------------------------------------------ image processing
def enhance(gray, cfg, s):
    """Flatten uneven lighting, then boost local contrast."""
    g = cv2.GaussianBlur(gray, (0, 0), cfg["denoise"] * s).astype(np.float32)
    background = cv2.GaussianBlur(g, (0, 0), cfg["light_sigma"] * s)
    flat = np.clip(g / (background + 1.0) * 128.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=cfg["clahe_clip"], tileGridSize=(8, 8))
    return clahe.apply(flat)


def edges_of(enhanced, cfg, s):
    k = odd(cfg["blur"] * s)
    smooth = cv2.GaussianBlur(enhanced, (k, k), 0)
    # Edge thresholds come from the image's own gradient strength, so they stay
    # sensible whatever the photo size, focus or brightness.
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.abs(gx) + np.abs(gy)
    m = max(2, int(0.05 * min(mag.shape)))                 # ignore the rim (warp padding)
    # Threshold = a fraction of the strongest edges (99th percentile), so faint paper or
    # board texture is ignored whether the board is dense with traces or nearly empty.
    strongest = float(np.percentile(mag[m:-m, m:-m], 99))
    high = max(20.0, cfg["edge_strength"] * strongest)
    return cv2.Canny(smooth, high / 3.0, high)


def _ncc(a, b, mask):
    """Normalised correlation (-1..1) of two images over the masked pixels."""
    m = mask > 0
    if np.count_nonzero(m) < 100:
        return -1.0
    x = a[m].astype(np.float32)
    y = b[m].astype(np.float32)
    x -= x.mean()
    y -= y.mean()
    d = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / d) if d > 1e-6 else -1.0


def quick_score(ref_enh, cand_enh):
    """Cheap similarity of two same-sized pictures (small copy, best of a few shifts).
    Used only to rank the possible board orientations."""
    sc = min(1.0, 400.0 / max(ref_enh.shape))
    a = cv2.GaussianBlur(cv2.resize(ref_enh, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), (5, 5), 0)
    b = cv2.GaussianBlur(cv2.resize(cand_enh, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA), (5, 5), 0)
    size = (a.shape[1], a.shape[0])
    ones = np.full(a.shape, 255, np.uint8)
    shifts = [(0.0, 0.0)]
    try:
        win = cv2.createHanningWindow(size, cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(np.float32(a), np.float32(b), win)
        shifts += [(dx, dy), (-dx, -dy)]
    except cv2.error:
        pass
    best = -1.0
    for dx, dy in shifts:
        T = np.float32([[1, 0, dx], [0, 1, dy]])
        wb = cv2.warpAffine(b, T, size)
        mk = cv2.erode(cv2.warpAffine(ones, T, size), np.ones((9, 9), np.uint8))
        best = max(best, _ncc(a, wb, mk))
    return best


def align(ref_enh, test_enh):
    """Find the transform that maps the test photo onto the reference.
    Returns (3x3 matrix, quality -1..1).

    Several starting guesses are tried (no move, a shift found by phase correlation,
    a match of image features) and the one that lines up best is refined. This copes
    with big shifts and with pictures that have few features."""
    h, w = ref_enh.shape
    sc = min(1.0, 1000.0 / max(h, w))
    rs = cv2.resize(ref_enh, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    ts = cv2.resize(test_enh, (rs.shape[1], rs.shape[0]), interpolation=cv2.INTER_AREA)
    rb = cv2.GaussianBlur(rs, (5, 5), 0)
    tb = cv2.GaussianBlur(ts, (5, 5), 0)
    size = (rs.shape[1], rs.shape[0])
    ones = np.full(rs.shape, 255, np.uint8)

    def score(H):
        warped = cv2.warpPerspective(tb, H, size)
        mask = cv2.erode(cv2.warpPerspective(ones, H, size), np.ones((9, 9), np.uint8))
        return _ncc(rb, warped, mask)

    candidates = [np.eye(3)]

    # Guess 1: a plain shift from phase correlation (works with little detail).
    try:
        win = cv2.createHanningWindow(size, cv2.CV_32F)
        (dx, dy), _ = cv2.phaseCorrelate(np.float32(rb), np.float32(tb), win)
        for sign in (1.0, -1.0):                      # try both directions; the score picks one
            T = np.eye(3)
            T[0, 2], T[1, 2] = sign * dx, sign * dy
            candidates.append(T)
    except cv2.error:
        pass

    # Guess 2: match image features (handles rotation too).
    try:
        orb = cv2.ORB_create(5000)
        k1, d1 = orb.detectAndCompute(ts, None)
        k2, d2 = orb.detectAndCompute(rs, None)
        if d1 is not None and d2 is not None and len(k1) > 10 and len(k2) > 10:
            m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
            m = sorted(m, key=lambda x: x.distance)[:600]
            if len(m) >= 10:
                src = np.float32([k1[x.queryIdx].pt for x in m]).reshape(-1, 1, 2)
                dst = np.float32([k2[x.trainIdx].pt for x in m]).reshape(-1, 1, 2)
                A, inl = cv2.estimateAffinePartial2D(
                    src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                if A is not None and inl is not None and int(inl.sum()) >= 10:
                    candidates.append(np.vstack([A, [0.0, 0.0, 1.0]]))
    except cv2.error:
        pass

    best = max(candidates, key=score)
    best_score = score(best)

    # Fine refinement (sub-pixel), kept only if it really improves the match.
    try:
        warped = cv2.warpPerspective(tb, best, size)
        W = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
        _, W = cv2.findTransformECC(rb, warped, W, cv2.MOTION_AFFINE, crit, None, 5)
        refined = np.linalg.inv(np.vstack([W, [0, 0, 1]]).astype(np.float64)) @ best
        sc2 = score(refined)
        if sc2 > best_score:
            best, best_score = refined, sc2
    except (cv2.error, TypeError):
        pass

    S = np.diag([sc, sc, 1.0])
    return np.linalg.inv(S) @ best @ S, float(best_score)


def find_defects(ref_edges, test_edges, valid, cfg, s, ref_enh, test_enh):
    tol = max(1, int(round(cfg["tolerance_px"] * s)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    near_ref = cv2.dilate(ref_edges, k)
    near_test = cv2.dilate(test_edges, k)

    missing = cv2.bitwise_and(ref_edges, cv2.bitwise_not(near_test))
    extra = cv2.bitwise_and(test_edges, cv2.bitwise_not(near_ref))
    missing[valid == 0] = 0
    extra[valid == 0] = 0

    combined = cv2.bitwise_or(missing, extra)
    mk = max(3, int(round(cfg["merge_px"] * s)))
    grouped = cv2.dilate(combined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)

    min_px = max(3, int(round(cfg["min_defect_px"] * s)))
    defects = []
    for i in range(1, n):
        x, y, w, h = stats[i][:4]
        inside = labels[y:y + h, x:x + w] == i
        m_px = int(np.count_nonzero(missing[y:y + h, x:x + w][inside]))
        e_px = int(np.count_nonzero(extra[y:y + h, x:x + w][inside]))
        if m_px + e_px < min_px:
            continue
        ys, xs = np.nonzero(combined[y:y + h, x:x + w] & (inside * 255).astype(np.uint8))
        if len(xs) == 0:
            continue
        bx, by = int(x + xs.min()), int(y + ys.min())
        bw, bh = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        # Decide the type from brightness: did copper disappear or appear here?
        # (A hairline crack creates a new edge across the trace, so edge counts alone mislead.)
        r = ref_enh[by:by + bh, bx:bx + bw].astype(np.float32)
        t = test_enh[by:by + bh, bx:bx + bw].astype(np.float32)
        delta = float(r.mean() - t.mean())            # > 0: reference was brighter here
        if abs(delta) < cfg["min_contrast"]:
            continue          # an edge flicker with no real change in the picture: noise, not a defect
        if abs(delta) >= 2.0:
            copper_lost = (delta > 0) == bool(cfg["traces_brighter"])
            kind = "MISSING" if copper_lost else "EXTRA"
        else:
            kind = "MISSING" if m_px >= e_px else "EXTRA"
        defects.append({"kind": kind, "box": (bx, by, bw, bh),
                        "missing_px": m_px, "extra_px": e_px, "delta": abs(delta)})
    defects.sort(key=lambda d: (d["box"][1], d["box"][0]))
    return defects, missing, extra


# ------------------------------------------------------------------ drawing
def draw_result(base_bgr, defects, missing, extra, ok):
    # A small board area makes a tiny picture; enlarge it so the banner and labels are readable.
    k = max(1.0, 900.0 / base_bgr.shape[1])
    if k > 1.0:
        base_bgr = cv2.resize(base_bgr, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        missing = cv2.resize(missing, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        extra = cv2.resize(extra, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        defects = [dict(d, box=tuple(int(round(v * k)) for v in d["box"])) for d in defects]
    out = base_bgr.copy()
    out[missing > 0] = MISSING_COLOR
    out[extra > 0] = EXTRA_COLOR
    H, W = out.shape[:2]
    t = max(2, W // 500)
    fs = max(0.6, W / 1600 * 0.7)
    for i, d in enumerate(defects, 1):
        x, y, w, h = d["box"]
        pad = max(10, W // 100)
        col = MISSING_COLOR if d["kind"] == "MISSING" else EXTRA_COLOR
        cv2.rectangle(out, (x - pad, y - pad), (x + w + pad, y + h + pad), col, t)
        label = f"{i}: {d['kind']}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        ty = y - pad - 6 if y - pad - th - 8 > 0 else y + h + pad + th + 6
        cv2.rectangle(out, (x - pad, ty - th - 4), (x - pad + tw + 6, ty + 4), (0, 0, 0), -1)
        cv2.putText(out, label, (x - pad + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, col, t, cv2.LINE_AA)

    bar_h = int(60 * max(1.0, W / 1600))
    bar = np.zeros((bar_h, W, 3), np.uint8)
    bar[:] = (60, 150, 40) if ok else (30, 30, 190)
    text = "PASS - no defects found" if ok else f"FAIL - {len(defects)} defect(s) found"
    cv2.putText(bar, text, (15, int(bar_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX,
                fs * 1.3, (255, 255, 255), t, cv2.LINE_AA)
    legend = "red = missing / broken trace    blue = extra copper / short"
    (lw, _), _ = cv2.getTextSize(legend, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, max(1, t - 1))
    if lw + 30 < W - 15 - 500:
        cv2.putText(bar, legend, (W - lw - 15, int(bar_h * 0.65)), cv2.FONT_HERSHEY_SIMPLEX,
                    fs * 0.8, (255, 255, 255), max(1, t - 1), cv2.LINE_AA)
    return np.vstack([bar, out])


def debug_sheet(ref_enh, test_enh, ref_edges, test_edges, missing, extra):
    def tile(img, label):
        im = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        k = 700.0 / im.shape[1]
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        cv2.putText(im, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        return im
    diff = np.zeros(ref_edges.shape + (3,), np.uint8)
    diff[ref_edges > 0] = (90, 90, 90)
    diff[missing > 0] = MISSING_COLOR
    diff[extra > 0] = EXTRA_COLOR
    diff = cv2.dilate(diff, np.ones((3, 3), np.uint8))
    top = np.hstack([tile(ref_enh, "reference (enhanced)"), tile(test_enh, "test (enhanced, aligned)")])
    bot = np.hstack([tile(ref_edges, "reference edges"), tile(test_edges, "test edges")])
    third = tile(diff, "differences (red=missing, blue=extra)")
    overlay = np.dstack([test_enh, test_enh, ref_enh])     # grey = lined up, coloured fringes = shifted
    check = tile(overlay, "alignment check (grey = aligned)")
    return np.vstack([top, bot, np.hstack([third, check])])


# ------------------------------------------------------------------ commands
def cmd_reference(args, cfg):
    img, _ = get_photo(args, cfg)
    Himg, Wimg = img.shape[:2]
    quad, how, auto = None, "", False
    dbg = {}
    if args.roi:
        quad, how = box_to_quad(parse_roi(args.roi)), "manual box (--roi)"
    elif not args.manual:
        quad, score, mode = detect_board(img, cfg, debug=dbg)
        if quad is not None:
            how = f"detected automatically, {mode} method (confidence {score:.2f})"
            auto = True
        else:
            print("Automatic board detection did not find a clear board outline. "
                  "Falling back to drawing the box by hand.")
    DATA.mkdir(parents=True, exist_ok=True)
    if args.debug and dbg:
        cand_path = DATA / "detect_candidates_reference.png"
        cv2.imwrite(str(cand_path), draw_candidates(img, dbg))
        print(f"Detection candidates (orange = considered, green = picked): {cand_path}")
    if quad is None:
        roi = pick_roi(img)
        if roi is None:
            sys.exit("No board area marked. Make sure the board differs in colour or brightness from "
                     "its surroundings so it can be found automatically, or pass --roi X,Y,W,H.")
        quad, how = box_to_quad(roi), "manual box"
    quad = order_quad(quad)
    if auto:
        quad = order_quad(inset_quad(quad, cfg["board_inset_px"] * Wimg / 1600.0))
    bw, bh = quad_sides(quad)
    Wb, Hb = int(round(bw)), int(round(bh))
    if min(Wb, Hb) < 100:
        sys.exit("The board area found is very small (under 100 px). Move the camera closer or "
                 "check the detection image.")
    board, _ = rectify(img, quad, Wb, Hb)

    cv2.imwrite(str(DATA / "reference.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
    cv2.imwrite(str(DATA / "reference_board.png"), board)
    (DATA / "reference_meta.json").write_text(json.dumps(
        {"w": Wb, "h": Hb, "photo_w": Wimg, "photo_h": Himg, "quad": quad.tolist()}, indent=2))
    save_config(cfg)
    overlay = draw_detection(img, quad, f"reference board: {how}")
    ov_path = DATA / "reference_detect.png"
    cv2.imwrite(str(ov_path), overlay)

    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    print(f"Reference saved: {DATA / 'reference.jpg'}")
    print(f"Board {how}: {Wb}x{Hb} px (straightened copy: reference_board.png)")
    print(f"Check the outline on: {ov_path}  (green = board edge, red dot = corner 1)")
    print(f"Sharpness score: {sharpness(gray):.0f}  (note it; a much lower value later means the focus has drifted)")
    if not args.no_open:
        open_file(ov_path)


def cmd_inspect(args, cfg):
    meta_path = DATA / "reference_meta.json"
    ref_path = DATA / "reference_board.png"
    ref_board = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
    if ref_board is None or not meta_path.exists():
        sys.exit("No reference found (or it was made with an older version of this program).\n"
                 "First run:  python pcb_inspect.py reference")
    meta = json.loads(meta_path.read_text())
    Wb, Hb = int(meta["w"]), int(meta["h"])
    Wref, Href = int(meta["photo_w"]), int(meta["photo_h"])
    s = Wref / 1600.0

    test_img, src_path = get_photo(args, cfg)
    if test_img.shape[1] != Wref or test_img.shape[0] != Href:
        print("Note: photo size differs from the reference photo; resizing it to match.")
        test_img = cv2.resize(test_img, (Wref, Href), interpolation=cv2.INTER_AREA)

    out_dir = DATA / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ---- 1. find the board in the photo
    dbg = {}
    if args.roi:
        quad, score, how = box_to_quad(parse_roi(args.roi)), 1.0, "manual box (--roi)"
    else:
        grow = 2 * cfg["board_inset_px"] * s          # the reference size is after the inset
        quad, score, mode = detect_board(test_img, cfg, ref_dims=(Wb + grow, Hb + grow), debug=dbg)
        how = f"auto, {mode} method, confidence {score:.2f}"
    if args.debug and dbg:
        cv2.imwrite(str(out_dir / "detect_candidates_latest.png"), draw_candidates(test_img, dbg))
    if quad is None:
        fail_path = out_dir / f"result_{stamp}.png"
        cv2.imwrite(str(fail_path), test_img)
        print("\nRESULT: CANNOT COMPARE - no board outline was found in the photo.")
        print("  Check that the whole board is in view and differs in colour or brightness from its")
        print("  surroundings, and that nothing else large is touching it. You can also pass --roi X,Y,W,H.")
        print(f"The photo that was taken: {fail_path}")
        if not args.no_open:
            open_file(fail_path)
        return 2
    quad = order_quad(quad)
    if not args.roi:
        quad = order_quad(inset_quad(quad, cfg["board_inset_px"] * s))
    cv2.imwrite(str(out_dir / "latest_detect.png"),
                draw_detection(test_img, quad, f"test board: {how}"))

    # ---- 2. cut out and straighten the board in every possible orientation
    ref_gray = cv2.cvtColor(ref_board, cv2.COLOR_BGR2GRAY)
    ref_enh = enhance(ref_gray, cfg, s)
    cands = []
    for k in range(4):
        q = np.roll(quad, -k, axis=0)
        qw, qh = quad_sides(q)
        if not (0.75 < qw / Wb < 1.33 and 0.75 < qh / Hb < 1.33):
            continue                       # this orientation does not fit the reference's shape
        col, Hr = rectify(test_img, q, Wb, Hb)
        enh = enhance(cv2.cvtColor(col, cv2.COLOR_BGR2GRAY), cfg, s)
        cands.append({"k": k, "col": col, "enh": enh, "Hr": Hr, "quick": quick_score(ref_enh, enh)})
    if not cands:
        print("\nRESULT: CANNOT COMPARE - the board found in the photo has a different shape/size "
              f"than the reference ({quad_sides(quad)[0]:.0f}x{quad_sides(quad)[1]:.0f} px "
              f"vs {Wb}x{Hb} px).")
        print("  Check that the same type of board is in view at the same camera distance.")
        print("  (Run with --debug and look at pcb_data/results/detect_candidates_latest.png.)")
        return 2

    # ---- 3. keep the orientation that matches the reference best
    cands.sort(key=lambda c: -c["quick"])
    for c in cands[:2]:
        c["M"], c["quality"] = align(ref_enh, c["enh"])
    best = max(cands[:2], key=lambda c: c["quality"])
    M, quality = best["M"], best["quality"]
    print(f"Board found ({how}); orientation resolved automatically (rotation step {best['k']} of 4).")

    test_enh, test_col = best["enh"], best["col"]
    he, we = ref_enh.shape
    test_enh_a = cv2.warpPerspective(test_enh, M, (we, he), flags=cv2.INTER_LINEAR)
    test_col_a = cv2.warpPerspective(test_col, M, (we, he), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full(test_enh.shape, 255, np.uint8), M, (we, he))
    valid = cv2.erode(valid, np.ones((odd(20 * s), odd(20 * s)), np.uint8))
    photo_to_board = M @ best["Hr"]                # photo pixels -> reference-board pixels

    sr, st = sharpness(ref_gray), sharpness(cv2.cvtColor(test_col, cv2.COLOR_BGR2GRAY))
    if st < 0.6 * sr:
        print(f"WARNING: the board is much blurrier than in the reference ({st:.0f} vs {sr:.0f}). Check focus.")

    print(f"Alignment quality: {quality:.2f}  (above ~0.6 is good)")
    if quality < 0.35:
        # Refuse to judge: comparing badly lined-up photos only produces false alarms.
        k = min(1.0, 700.0 / max(ref_board.shape[:2]))
        pair = np.hstack([cv2.resize(ref_board, None, fx=k, fy=k), cv2.resize(test_col, None, fx=k, fy=k)])
        bar = np.zeros((50, pair.shape[1], 3), np.uint8)
        bar[:] = (0, 120, 230)
        cv2.putText(bar, "CANNOT COMPARE - boards could not be lined up   (left: reference, right: this board)",
                    (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        out_path = out_dir / f"result_{stamp}.png"
        cv2.imwrite(str(out_path), np.vstack([bar, pair]))
        print("\nRESULT: CANNOT COMPARE - the two boards could not be lined up reliably.")
        print("  Check that it is the same type of board, in focus, with the same light, and that")
        print("  the detection image (pcb_data/results/latest_detect.png) shows the outline on the board.")
        print(f"Image showing both boards: {out_path}")
        if not args.no_open:
            open_file(out_path)
        return 2
    if quality < 0.6:
        print("WARNING: weak alignment - treat the result with caution.")

    # ---- 4. compare
    h, w = ref_enh.shape
    tb = cfg["traces_brighter"]
    if isinstance(tb, str):                       # "auto": traces are the minority, so look at the skew
        v = ref_enh[ref_enh > 0].astype(np.float32)
        skew = float(((v - v.mean()) ** 3).mean() / (v.std() ** 3 + 1e-6))
        tb = skew > 0
        print(f"Traces look {'lighter' if tb else 'darker'} than the background (detected automatically).")
    cfg = dict(cfg, traces_brighter=bool(tb))
    # Ignore a thin strip along the rim of the board (edge detection is unreliable there),
    # but never more than 8% of the area.
    b = max(1, int(min(cfg["border_px"] * s, 0.08 * min(h, w))))
    valid[:b, :] = 0
    valid[-b:, :] = 0
    valid[:, :b] = 0
    valid[:, -b:] = 0

    ref_edges = edges_of(ref_enh, cfg, s)
    test_edges = edges_of(test_enh_a, cfg, s)
    defects, missing, extra = find_defects(ref_edges, test_edges, valid, cfg, s, ref_enh, test_enh_a)
    if len(defects) > 60:
        print(f"WARNING: {len(defects)} defects is suspicious - probably misalignment, lighting or focus. "
              "Run with --debug to see why.")

    ok = len(defects) == 0
    result = draw_result(test_col_a, defects, missing, extra, ok)

    out_path = out_dir / f"result_{stamp}.png"
    cv2.imwrite(str(out_path), result)
    cv2.imwrite(str(out_dir / "latest_result.png"), result)

    if args.debug:
        dbg_img = debug_sheet(ref_enh, test_enh_a, ref_edges, test_edges, missing, extra)
        dbg_path = out_dir / f"debug_{stamp}.png"
        cv2.imwrite(str(dbg_path), dbg_img)
        print(f"Debug image: {dbg_path}")

    print()
    inv = np.linalg.inv(photo_to_board)
    for i, d in enumerate(defects, 1):
        x, y, bw, bh = d["box"]
        p = inv @ np.array([x + bw / 2.0, y + bh / 2.0, 1.0])
        px, py = p[0] / p[2], p[1] / p[2]
        print(f"  #{i} {d['kind']:<8} at board x={x}, y={y} (upright board picture), "
              f"photo x={px:.0f}, y={py:.0f}, size {bw}x{bh}, "
              f"{d['missing_px'] + d['extra_px']} edge px, brightness change {d['delta']:.0f}")
    print(f"RESULT: {'PASS' if ok else 'FAIL'}   ({len(defects)} defect(s))")
    print(f"Result image: {out_path}")
    if not args.no_open:
        open_file(out_path)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="PCB inspection with an ESP32-CAM over USB serial")
    ap.add_argument("command", choices=["reference", "inspect"])
    ap.add_argument("--file", help="use this photo instead of the camera")
    ap.add_argument("--port", help="serial port of the camera, e.g. COM3 or /dev/ttyUSB0 (remembered)")
    ap.add_argument("--baud", type=int, help="serial speed; must match BAUD_RATE in pcb_cam.ino (remembered)")
    ap.add_argument("--roi", help="board area as X,Y,W,H in photo pixels (skips auto-detection)")
    ap.add_argument("--manual", action="store_true", help="reference: draw the board box by hand")
    ap.add_argument("--debug", action="store_true",
                    help="also save the edge-map debug image and the board-detection candidates image")
    ap.add_argument("--no-open", action="store_true", help="do not open the result image")
    args = ap.parse_args()

    cfg = load_config()
    changed = False
    if args.port:
        cfg["port"] = args.port
        changed = True
    if args.baud:
        cfg["baud"] = args.baud
        changed = True
    if changed:
        save_config(cfg)

    if args.command == "reference":
        cmd_reference(args, cfg)
        return 0
    return cmd_inspect(args, cfg)


if __name__ == "__main__":
    sys.exit(main())