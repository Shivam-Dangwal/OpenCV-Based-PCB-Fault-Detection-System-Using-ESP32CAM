#!/usr/bin/env python3
"""
pcb_gui.py - Clean Desktop UI (PySide6) for ESP32-CAM PCB Fault Inspection
Place this file in the same folder as pcb_inspect.py.
"""
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import serial.tools.list_ports
from PySide6.QtCore import Qt, QThread, Signal, QRectF
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

# Import core backend functions & constants from your existing script
import pcb_inspect as core


# ------------------------------------------------------------------ Helpers
def cv_to_pixmap(bgr_img: np.ndarray) -> QPixmap:
    """Convert an OpenCV BGR image to a Qt QPixmap."""
    if bgr_img is None:
        return QPixmap()
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


# ------------------------------------------------------------------ Zoomable Image Viewer
class ImageViewer(QGraphicsView):
    """Smooth zoom & pan viewer for PCB inspection outputs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)

        self.setRenderHints(QPainter.Antialiasing |
                            QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setFrameShape(QFrame.NoFrame)
        self.setBackgroundBrush(QColor("#0d1117"))
        self._zoom = 0

    def set_image(self, pixmap: QPixmap):
        self._zoom = 0
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        self.fit_in_view()

    def fit_in_view(self):
        if self._pixmap_item.pixmap().isNull():
            return
        self.resetTransform()
        self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)
        self._zoom = 0

    def wheelEvent(self, event: QWheelEvent):
        if self._pixmap_item.pixmap().isNull():
            return
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self._zoom += 1 if factor > 1 else -1
        if self._zoom < -5:
            self._zoom = -5
            return
        self.scale(factor, factor)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._zoom == 0:
            self.fit_in_view()


# ------------------------------------------------------------------ Background Worker
class InspectionWorker(QThread):
    """Runs camera capture + OpenCV pipeline off the main UI thread."""

    status_update = Signal(str)
    reference_done = Signal(dict)
    inspect_done = Signal(dict)
    failed = Signal(str)

    def __init__(self, mode: str, cfg: dict, file_path: str | None = None, debug: bool = False):
        super().__init__()
        self.mode = mode  # "reference" or "inspect"
        self.cfg = dict(cfg)
        self.file_path = file_path
        self.debug = debug

    def _acquire_image(self):
        if self.file_path:
            self.status_update.emit(
                f"Loading image: {Path(self.file_path).name}...")
            img = cv2.imread(self.file_path, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(
                    f"Could not read image file: {self.file_path}")
            return img, Path(self.file_path)

        self.status_update.emit(
            f"Capturing single shot from {self.cfg['port']} @ {self.cfg['baud']} baud ({self.cfg['size']})..."
        )
        # capture() calls sys.exit() on serial failure; catch SystemExit cleanly
        try:
            return core.capture(self.cfg)
        except SystemExit as e:
            raise RuntimeError(str(e))

    def run(self):
        try:
            if self.mode == "reference":
                self._run_reference()
            else:
                self._run_inspect()
        except Exception as e:
            traceback.print_exc()
            self.failed.emit(str(e))

    def _run_reference(self):
        img, _ = self._acquire_image()
        Himg, Wimg = img.shape[:2]

        self.status_update.emit(
            "Detecting PCB outline & straightening board...")
        quad, score, mode = core.detect_board(img, self.cfg)
        if quad is None:
            raise RuntimeError(
                "Automatic board detection could not find a clear PCB outline.\n"
                "Ensure the entire board is visible on a plain, high-contrast background."
            )

        quad = core.order_quad(quad)
        quad = core.order_quad(
            core.inset_quad(quad, self.cfg["board_inset_px"] * Wimg / 1600.0)
        )
        bw, bh = core.quad_sides(quad)
        Wb, Hb = int(round(bw)), int(round(bh))
        if min(Wb, Hb) < 100:
            raise RuntimeError(
                "Detected board area is too small (< 100 px). Move camera closer.")

        board, _ = core.rectify(img, quad, Wb, Hb)

        core.DATA.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(core.DATA / "reference.jpg"),
                    img, [cv2.IMWRITE_JPEG_QUALITY, 97])
        cv2.imwrite(str(core.DATA / "reference_board.png"), board)
        (core.DATA / "reference_meta.json").write_text(
            json.dumps(
                {"w": Wb, "h": Hb, "photo_w": Wimg,
                    "photo_h": Himg, "quad": quad.tolist()},
                indent=2,
            )
        )
        core.save_config(self.cfg)

        how = f"auto ({mode}, conf {score:.2f})"
        overlay = core.draw_detection(img, quad, f"reference board: {how}")
        ov_path = core.DATA / "reference_detect.png"
        cv2.imwrite(str(ov_path), overlay)

        gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
        sharp = core.sharpness(gray)

        self.reference_done.emit(
            {
                "board": board,
                "overlay": overlay,
                "w": Wb,
                "h": Hb,
                "sharpness": sharp,
                "confidence": score,
                "method": mode,
            }
        )

    def _run_inspect(self):
        meta_path = core.DATA / "reference_meta.json"
        ref_path = core.DATA / "reference_board.png"
        ref_board = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
        if ref_board is None or not meta_path.exists():
            raise RuntimeError(
                "No registered reference board found. Please register a reference first.")

        meta = json.loads(meta_path.read_text())
        Wb, Hb = int(meta["w"]), int(meta["h"])
        Wref, Href = int(meta["photo_w"]), int(meta["photo_h"])
        s = Wref / 1600.0

        test_img, _ = self._acquire_image()
        if test_img.shape[1] != Wref or test_img.shape[0] != Href:
            test_img = cv2.resize(test_img, (Wref, Href),
                                  interpolation=cv2.INTER_AREA)

        out_dir = core.DATA / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.status_update.emit("Locating PCB in captured frame...")
        grow = 2 * self.cfg["board_inset_px"] * s
        quad, score, mode = core.detect_board(
            test_img, self.cfg, ref_dims=(Wb + grow, Hb + grow))

        if quad is None:
            fail_path = out_dir / f"result_{stamp}.png"
            cv2.imwrite(str(fail_path), test_img)
            self.inspect_done.emit(
                {
                    "verdict": "CANNOT COMPARE",
                    "reason": "No PCB outline was detected in the captured image.",
                    "result_img": test_img,
                    "debug_img": None,
                    "defects": [],
                    "quality": 0.0,
                    "sharpness_ref": 0.0,
                    "sharpness_test": 0.0,
                    "rotation_step": "-",
                    "out_path": str(fail_path),
                }
            )
            return

        quad = core.order_quad(quad)
        quad = core.order_quad(core.inset_quad(
            quad, self.cfg["board_inset_px"] * s))
        cv2.imwrite(
            str(out_dir / "latest_detect.png"),
            core.draw_detection(
                test_img, quad, f"test board: auto ({mode}, {score:.2f})"),
        )

        self.status_update.emit(
            "Resolving orientation & aligning with golden reference...")
        ref_gray = cv2.cvtColor(ref_board, cv2.COLOR_BGR2GRAY)
        ref_enh = core.enhance(ref_gray, self.cfg, s)

        cands = []
        for k in range(4):
            q = np.roll(quad, -k, axis=0)
            qw, qh = core.quad_sides(q)
            if not (0.75 < qw / Wb < 1.33 and 0.75 < qh / Hb < 1.33):
                continue
            col, Hr = core.rectify(test_img, q, Wb, Hb)
            enh = core.enhance(cv2.cvtColor(
                col, cv2.COLOR_BGR2GRAY), self.cfg, s)
            cands.append({"k": k, "col": col, "enh": enh, "Hr": Hr,
                         "quick": core.quick_score(ref_enh, enh)})

        if not cands:
            self.inspect_done.emit(
                {
                    "verdict": "CANNOT COMPARE",
                    "reason": "Detected board aspect ratio/size does not match the reference board.",
                    "result_img": test_img,
                    "debug_img": None,
                    "defects": [],
                    "quality": 0.0,
                    "sharpness_ref": core.sharpness(ref_gray),
                    "sharpness_test": 0.0,
                    "rotation_step": "-",
                    "out_path": "",
                }
            )
            return

        cands.sort(key=lambda c: -c["quick"])
        for c in cands[:2]:
            c["M"], c["quality"] = core.align(ref_enh, c["enh"])
        best = max(cands[:2], key=lambda c: c["quality"])
        M, quality = best["M"], best["quality"]

        test_enh, test_col = best["enh"], best["col"]
        he, we = ref_enh.shape
        test_enh_a = cv2.warpPerspective(
            test_enh, M, (we, he), flags=cv2.INTER_LINEAR)
        test_col_a = cv2.warpPerspective(
            test_col, M, (we, he), flags=cv2.INTER_LINEAR)
        valid = cv2.warpPerspective(
            np.full(test_enh.shape, 255, np.uint8), M, (we, he))
        valid = cv2.erode(valid, np.ones(
            (core.odd(20 * s), core.odd(20 * s)), np.uint8))
        photo_to_board = M @ best["Hr"]

        sr = core.sharpness(ref_gray)
        st = core.sharpness(cv2.cvtColor(test_col, cv2.COLOR_BGR2GRAY))

        if quality < 0.35:
            k = min(1.0, 700.0 / max(ref_board.shape[:2]))
            pair = np.hstack(
                [cv2.resize(ref_board, None, fx=k, fy=k),
                 cv2.resize(test_col, None, fx=k, fy=k)]
            )
            out_path = out_dir / f"result_{stamp}.png"
            cv2.imwrite(str(out_path), pair)
            self.inspect_done.emit(
                {
                    "verdict": "CANNOT COMPARE",
                    "reason": f"Alignment quality too low ({quality:.2f} < 0.35). Check lighting/focus.",
                    "result_img": pair,
                    "debug_img": None,
                    "defects": [],
                    "quality": quality,
                    "sharpness_ref": sr,
                    "sharpness_test": st,
                    "rotation_step": f"{best['k'] * 90}°",
                    "out_path": str(out_path),
                }
            )
            return

        self.status_update.emit(
            "Extracting copper traces & comparing edges...")
        h, w = ref_enh.shape
        tb = self.cfg["traces_brighter"]
        if isinstance(tb, str):
            v = ref_enh[ref_enh > 0].astype(np.float32)
            skew = float(((v - v.mean()) ** 3).mean() / (v.std() ** 3 + 1e-6))
            tb = skew > 0
        cfg_run = dict(self.cfg, traces_brighter=bool(tb))

        b = max(1, int(min(cfg_run["border_px"] * s, 0.08 * min(h, w))))
        valid[:b, :] = 0
        valid[-b:, :] = 0
        valid[:, :b] = 0
        valid[:, -b:] = 0

        ref_edges = core.edges_of(ref_enh, cfg_run, s)
        test_edges = core.edges_of(test_enh_a, cfg_run, s)
        defects, missing, extra = core.find_defects(
            ref_edges, test_edges, valid, cfg_run, s, ref_enh, test_enh_a
        )

        ok = len(defects) == 0
        result_img = core.draw_result(test_col_a, defects, missing, extra, ok)
        out_path = out_dir / f"result_{stamp}.png"
        cv2.imwrite(str(out_path), result_img)
        cv2.imwrite(str(out_dir / "latest_result.png"), result_img)

        dbg_img = None
        if self.debug:
            dbg_img = core.debug_sheet(
                ref_enh, test_enh_a, ref_edges, test_edges, missing, extra)
            cv2.imwrite(str(out_dir / f"debug_{stamp}.png"), dbg_img)

        inv = np.linalg.inv(photo_to_board)
        for d in defects:
            x, y, bw, bh = d["box"]
            p = inv @ np.array([x + bw / 2.0, y + bh / 2.0, 1.0])
            d["photo_xy"] = (int(round(p[0] / p[2])), int(round(p[1] / p[2])))

        self.inspect_done.emit(
            {
                "verdict": "PASS" if ok else "FAIL",
                "reason": "All traces match reference within tolerance."
                if ok
                else f"{len(defects)} trace defect(s) detected.",
                "result_img": result_img,
                "debug_img": dbg_img,
                "defects": defects,
                "quality": quality,
                "sharpness_ref": sr,
                "sharpness_test": st,
                "rotation_step": f"{best['k'] * 90}°",
                "out_path": str(out_path),
            }
        )


# ------------------------------------------------------------------ Scoreboard Metric Tile
class StatTile(QFrame):
    """Motorsport-style telemetry readout card."""

    def __init__(self, title: str, value: str = "--", sub: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("StatTile")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(4)

        self.lbl_title = QLabel(title.upper())
        self.lbl_title.setObjectName("StatTitle")

        self.lbl_value = QLabel(value)
        self.lbl_value.setObjectName("StatValue")

        self.lbl_sub = QLabel(sub)
        self.lbl_sub.setObjectName("StatSub")

        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_value)
        lay.addWidget(self.lbl_sub)

    def set_data(self, value: str, sub: str = "", accent: str | None = None):
        self.lbl_value.setText(value)
        self.lbl_sub.setText(sub)
        if accent:
            self.lbl_value.setStyleSheet(f"color: {accent};")
        else:
            self.lbl_value.setStyleSheet("")


# ------------------------------------------------------------------ Main Window
class PCBInspectorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.cfg = core.load_config()
        self.worker: InspectionWorker | None = None
        self.last_result_data: dict | None = None

        self.setWindowTitle("PCB Optical Inspection Station")
        self.resize(1340, 840)
        self.setMinimumSize(1100, 720)

        self._build_ui()
        self._apply_styles()
        self._refresh_ports()
        self._load_existing_reference()

    # -------------------------------------------------------------- UI Construction
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ---- Top Minimalist Header Bar
        header = QFrame()
        header.setObjectName("TopBar")
        header.setFixedHeight(64)
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(24, 0, 24, 0)
        h_lay.setSpacing(14)

        brand = QLabel("PCB Fault Detection System")
        brand.setObjectName("BrandTitle")
        h_lay.addWidget(brand)

        h_lay.addStretch()

        # Serial Port Selector
        h_lay.addWidget(QLabel("PORT"))
        self.cmb_port = QComboBox()
        self.cmb_port.setMinimumWidth(140)
        self.cmb_port.setEditable(True)
        h_lay.addWidget(self.cmb_port)

        btn_refresh = QPushButton("↻")
        btn_refresh.setObjectName("IconBtn")
        btn_refresh.setToolTip("Refresh serial ports")
        btn_refresh.setFixedSize(34, 34)
        btn_refresh.clicked.connect(self._refresh_ports)
        h_lay.addWidget(btn_refresh)

        # Frame Size Selector
        h_lay.addWidget(QLabel("RES"))
        self.cmb_size = QComboBox()
        self.cmb_size.addItems(
            ["VGA", "SVGA", "XGA", "SXGA", "UXGA", "QXGA", "QSXGA"])
        self.cmb_size.setCurrentText(self.cfg.get("size", "UXGA"))
        h_lay.addWidget(self.cmb_size)

        # Debug Toggle
        self.chk_debug = QCheckBox("Save Edge Debug")
        self.chk_debug.setToolTip(
            "Generate 6-panel edge & alignment diagnostic sheet")
        h_lay.addWidget(self.chk_debug)

        main_layout.addWidget(header)

        # ---- Stacked Pages: 0 = Home Station, 1 = Scoreboard Result
        self.stack = QStackedWidget()
        main_layout.addWidget(self.stack, 1)

        self.stack.addWidget(self._build_home_page())
        self.stack.addWidget(self._build_scoreboard_page())

        # ---- Subtle Bottom Status Bar
        self.status_bar = QFrame()
        self.status_bar.setObjectName("BottomBar")
        self.status_bar.setFixedHeight(36)
        b_lay = QHBoxLayout(self.status_bar)
        b_lay.setContentsMargins(24, 0, 24, 0)

        self.lbl_status = QLabel("Ready — Single-shot ESP32-CAM mode")
        self.lbl_status.setObjectName("StatusText")
        b_lay.addWidget(self.lbl_status)

        b_lay.addStretch()

        self.progress = QProgressBar()
        self.progress.setFixedWidth(220)
        self.progress.setFixedHeight(10)
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 0)
        self.progress.hide()
        b_lay.addWidget(self.progress)

        main_layout.addWidget(self.status_bar)

    def _build_home_page(self) -> QWidget:
        page = QWidget()
        outer = QHBoxLayout(page)
        outer.setContentsMargins(48, 36, 48, 36)
        outer.setSpacing(40)

        # ---- Left Column: Golden Reference Preview Card
        ref_card = QFrame()
        ref_card.setObjectName("Card")
        ref_lay = QVBoxLayout(ref_card)
        ref_lay.setContentsMargins(24, 24, 24, 24)
        ref_lay.setSpacing(14)

        top_row = QHBoxLayout()
        lbl_sec = QLabel("GOLDEN REFERENCE BOARD")
        lbl_sec.setObjectName("SectionLabel")
        self.lbl_ref_badge = QLabel("NOT REGISTERED")
        self.lbl_ref_badge.setObjectName("BadgeWarn")
        top_row.addWidget(lbl_sec)
        top_row.addStretch()
        top_row.addWidget(self.lbl_ref_badge)
        ref_lay.addLayout(top_row)

        self.lbl_ref_preview = QLabel(
            "No reference board registered yet.\nClick 'Register Reference' to capture a known-good PCB.")
        self.lbl_ref_preview.setObjectName("PreviewBox")
        self.lbl_ref_preview.setAlignment(Qt.AlignCenter)
        self.lbl_ref_preview.setMinimumSize(480, 380)
        self.lbl_ref_preview.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding)
        ref_lay.addWidget(self.lbl_ref_preview, 1)

        self.lbl_ref_specs = QLabel("Dimensions: —   |   Focus Sharpness: —")
        self.lbl_ref_specs.setObjectName("MutedText")
        ref_lay.addWidget(self.lbl_ref_specs)

        outer.addWidget(ref_card, 3)

        # ---- Right Column: Clean Action Workflow
        ctrl_col = QVBoxLayout()
        ctrl_col.setSpacing(20)
        ctrl_col.addStretch(1)

        hero_title = QLabel("Automated Optical\nPCB Fault Detection")
        hero_title.setObjectName("HeroTitle")
        ctrl_col.addWidget(hero_title)

        hero_sub = QLabel(
            "1. Place a verified defect-free PCB under the camera and register it as your reference.\n"
            "2. Swap in a test board and run inspection to detect open traces, cracks, and shorts."
        )
        hero_sub.setObjectName("HeroSub")
        hero_sub.setWordWrap(True)
        ctrl_col.addWidget(hero_sub)

        ctrl_col.addSpacing(12)

        # Step 1 Button: Register Reference
        self.btn_register = QPushButton("  1.  REGISTER REFERENCE PCB")
        self.btn_register.setObjectName("SecondaryAction")
        self.btn_register.setFixedHeight(64)
        self.btn_register.setCursor(Qt.PointingHandCursor)
        self.btn_register.clicked.connect(
            lambda: self._start_task("reference", use_file=False))
        ctrl_col.addWidget(self.btn_register)

        # Step 2 Button: Inspect Test PCB
        self.btn_inspect = QPushButton("  2.  CAPTURE & INSPECT TEST PCB")
        self.btn_inspect.setObjectName("PrimaryAction")
        self.btn_inspect.setFixedHeight(74)
        self.btn_inspect.setCursor(Qt.PointingHandCursor)
        self.btn_inspect.clicked.connect(
            lambda: self._start_task("inspect", use_file=False))
        ctrl_col.addWidget(self.btn_inspect)

        # Offline / File Test Links (subtle, uncluttered)
        file_row = QHBoxLayout()
        file_row.setSpacing(12)
        self.btn_ref_file = QPushButton("Load Reference from File...")
        self.btn_ref_file.setObjectName("GhostBtn")
        self.btn_ref_file.setCursor(Qt.PointingHandCursor)
        self.btn_ref_file.clicked.connect(
            lambda: self._start_task("reference", use_file=True))

        self.btn_test_file = QPushButton("Inspect Image File...")
        self.btn_test_file.setObjectName("GhostBtn")
        self.btn_test_file.setCursor(Qt.PointingHandCursor)
        self.btn_test_file.clicked.connect(
            lambda: self._start_task("inspect", use_file=True))

        file_row.addWidget(self.btn_ref_file)
        file_row.addWidget(self.btn_test_file)
        ctrl_col.addLayout(file_row)

        ctrl_col.addStretch(2)
        outer.addLayout(ctrl_col, 2)
        return page

    def _build_scoreboard_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(28, 20, 28, 20)
        lay.setSpacing(16)

        # ---- Top Racing-Style Verdict Banner
        self.verdict_banner = QFrame()
        self.verdict_banner.setObjectName("VerdictBannerPass")
        self.verdict_banner.setFixedHeight(88)
        v_lay = QHBoxLayout(self.verdict_banner)
        v_lay.setContentsMargins(28, 12, 28, 12)

        verdict_left = QVBoxLayout()
        verdict_left.setSpacing(2)
        self.lbl_verdict_tag = QLabel("INSPECTION COMPLETE // FINAL VERDICT")
        self.lbl_verdict_tag.setObjectName("VerdictTag")
        self.lbl_verdict_main = QLabel("PASS — BOARD VERIFIED")
        self.lbl_verdict_main.setObjectName("VerdictMain")
        verdict_left.addWidget(self.lbl_verdict_tag)
        verdict_left.addWidget(self.lbl_verdict_main)
        v_lay.addLayout(verdict_left)

        v_lay.addStretch()

        self.lbl_verdict_sub = QLabel("0 DEFECTS DETECTED")
        self.lbl_verdict_sub.setObjectName("VerdictScore")
        v_lay.addWidget(self.lbl_verdict_sub)

        lay.addWidget(self.verdict_banner)

        # ---- Center Split: Left Annotated Board Viewer | Right Telemetry Scoreboard
        mid = QHBoxLayout()
        mid.setSpacing(20)

        # Left Viewer Container
        viewer_card = QFrame()
        viewer_card.setObjectName("Card")
        vc_lay = QVBoxLayout(viewer_card)
        vc_lay.setContentsMargins(12, 12, 12, 12)
        vc_lay.setSpacing(8)

        view_toolbar = QHBoxLayout()
        lbl_v = QLabel("DEFECT OVERLAY MAP  (Scroll to Zoom • Drag to Pan)")
        lbl_v.setObjectName("SectionLabel")
        view_toolbar.addWidget(lbl_v)
        view_toolbar.addStretch()

        self.btn_toggle_view = QPushButton("Show Edge Debug")
        self.btn_toggle_view.setObjectName("SmallBtn")
        self.btn_toggle_view.setCheckable(True)
        self.btn_toggle_view.clicked.connect(self._toggle_result_debug_view)
        view_toolbar.addWidget(self.btn_toggle_view)

        btn_fit = QPushButton("Reset Zoom")
        btn_fit.setObjectName("SmallBtn")
        btn_fit.clicked.connect(lambda: self.viewer.fit_in_view())
        view_toolbar.addWidget(btn_fit)

        vc_lay.addLayout(view_toolbar)

        self.viewer = ImageViewer()
        vc_lay.addWidget(self.viewer, 1)
        mid.addWidget(viewer_card, 3)

        # Right Scoreboard Telemetry Panel
        right_panel = QVBoxLayout()
        right_panel.setSpacing(14)

        # 2x2 Telemetry Grid
        grid = QGridLayout()
        grid.setSpacing(12)
        self.tile_defects = StatTile(
            "Total Defects", "0", "0 Missing • 0 Extra")
        self.tile_align = StatTile("Alignment Lock", "0.00", "Target > 0.60")
        self.tile_sharp = StatTile("Optical Sharpness", "0", "Ref: 0")
        self.tile_orient = StatTile("Board Rotation", "0°", "Auto-rectified")

        grid.addWidget(self.tile_defects, 0, 0)
        grid.addWidget(self.tile_align, 0, 1)
        grid.addWidget(self.tile_sharp, 1, 0)
        grid.addWidget(self.tile_orient, 1, 1)
        right_panel.addLayout(grid)

        # Defect Breakdown Table
        tbl_card = QFrame()
        tbl_card.setObjectName("Card")
        tbl_lay = QVBoxLayout(tbl_card)
        tbl_lay.setContentsMargins(16, 14, 16, 14)
        tbl_lay.setSpacing(8)

        lbl_tbl = QLabel("DETECTED ANOMALIES LOG")
        lbl_tbl.setObjectName("SectionLabel")
        tbl_lay.addWidget(lbl_tbl)

        self.tbl_defects = QTableWidget(0, 4)
        self.tbl_defects.setHorizontalHeaderLabels(
            ["#", "TYPE", "BOARD (X, Y)", "SIZE / Δ"])
        self.tbl_defects.verticalHeader().setVisible(False)
        self.tbl_defects.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_defects.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_defects.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_defects.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeToContents)
        tbl_lay.addWidget(self.tbl_defects, 1)

        right_panel.addWidget(tbl_card, 1)

        # Scoreboard Action Buttons
        nav_row = QHBoxLayout()
        nav_row.setSpacing(12)

        self.btn_back_home = QPushButton("←  HOME STATION")
        self.btn_back_home.setObjectName("SecondaryAction")
        self.btn_back_home.setFixedHeight(54)
        self.btn_back_home.setCursor(Qt.PointingHandCursor)
        self.btn_back_home.clicked.connect(self._go_home)

        self.btn_next_board = QPushButton("INSPECT NEXT PCB  →")
        self.btn_next_board.setObjectName("PrimaryAction")
        self.btn_next_board.setFixedHeight(54)
        self.btn_next_board.setCursor(Qt.PointingHandCursor)
        self.btn_next_board.clicked.connect(
            lambda: self._start_task("inspect", use_file=False))

        nav_row.addWidget(self.btn_back_home, 1)
        nav_row.addWidget(self.btn_next_board, 2)
        right_panel.addLayout(nav_row)

        mid.addLayout(right_panel, 2)
        lay.addLayout(mid, 1)
        return page

    # -------------------------------------------------------------- Logic & Slots
    def _refresh_ports(self):
        current = self.cmb_port.currentText() or self.cfg.get("port", "COM3")
        self.cmb_port.clear()
        ports = [p.device for p in serial.tools.list_ports.comports()]
        if ports:
            self.cmb_port.addItems(ports)
        if current in ports:
            self.cmb_port.setCurrentText(current)
        elif ports:
            self.cmb_port.setCurrentIndex(0)
        else:
            self.cmb_port.setEditText(current)

    def _load_existing_reference(self):
        meta_path = core.DATA / "reference_meta.json"
        board_path = core.DATA / "reference_board.png"
        if meta_path.exists() and board_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
                board = cv2.imread(str(board_path), cv2.IMREAD_COLOR)
                if board is not None:
                    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
                    sharp = core.sharpness(gray)
                    self._update_reference_card(
                        board, meta["w"], meta["h"], sharp)
                    self.btn_inspect.setEnabled(True)
                    return
            except Exception:
                pass
        self.btn_inspect.setEnabled(False)

    def _update_reference_card(self, board_bgr: np.ndarray, w: int, h: int, sharp: float):
        pix = cv_to_pixmap(board_bgr)
        scaled = pix.scaled(520, 380, Qt.KeepAspectRatio,
                            Qt.SmoothTransformation)
        self.lbl_ref_preview.setPixmap(scaled)
        self.lbl_ref_badge.setText("ACTIVE REFERENCE")
        self.lbl_ref_badge.setObjectName("BadgeOk")
        self.lbl_ref_badge.style().unpolish(self.lbl_ref_badge)
        self.lbl_ref_badge.style().polish(self.lbl_ref_badge)
        self.lbl_ref_specs.setText(
            f"Rectified Size: {w} × {h} px   |   Focus Sharpness: {sharp:.0f}"
        )
        self.btn_inspect.setEnabled(True)

    def _set_busy(self, busy: bool, msg: str = ""):
        for btn in (
            self.btn_register,
            self.btn_inspect,
            self.btn_ref_file,
            self.btn_test_file,
            self.btn_next_board,
            self.btn_back_home,
        ):
            btn.setEnabled(not busy)
        if not busy and not (core.DATA / "reference_meta.json").exists():
            self.btn_inspect.setEnabled(False)
        self.progress.setVisible(busy)
        if msg:
            self.lbl_status.setText(msg)

    def _start_task(self, mode: str, use_file: bool = False):
        if self.worker and self.worker.isRunning():
            return

        file_path = None
        if use_file:
            title = "Select Golden Reference PCB Image" if mode == "reference" else "Select Test PCB Image"
            file_path, _ = QFileDialog.getOpenFileName(
                self, title, "", "Images (*.png *.jpg *.jpeg *.bmp)"
            )
            if not file_path:
                return

        # Sync UI settings into config
        self.cfg["port"] = self.cmb_port.currentText(
        ).strip() or self.cfg["port"]
        self.cfg["size"] = self.cmb_size.currentText()
        core.save_config(self.cfg)

        self._set_busy(True, "Initializing...")
        self.worker = InspectionWorker(
            mode=mode,
            cfg=self.cfg,
            file_path=file_path,
            debug=self.chk_debug.isChecked(),
        )
        self.worker.status_update.connect(self.lbl_status.setText)
        self.worker.reference_done.connect(self._on_reference_done)
        self.worker.inspect_done.connect(self._on_inspect_done)
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.start()

    def _on_reference_done(self, data: dict):
        self._set_busy(
            False, f"Reference registered ({data['w']}×{data['h']} px, confidence {data['confidence']:.2f}).")
        self._update_reference_card(
            data["board"], data["w"], data["h"], data["sharpness"])
        self.stack.setCurrentIndex(0)

    def _on_inspect_done(self, data: dict):
        self._set_busy(
            False, f"Inspection complete — Verdict: {data['verdict']}")
        self.last_result_data = data
        self._populate_scoreboard(data)
        self.stack.setCurrentIndex(1)

    def _on_worker_failed(self, err_msg: str):
        self._set_busy(False, "Operation failed — check details.")
        QMessageBox.warning(self, "Inspection Notice", err_msg)

    def _populate_scoreboard(self, data: dict):
        verdict = data["verdict"]
        defects = data["defects"]

        # Banner styling
        if verdict == "PASS":
            self.verdict_banner.setObjectName("VerdictBannerPass")
            self.lbl_verdict_main.setText("PASS  //  BOARD VERIFIED")
            self.lbl_verdict_sub.setText("0 DEFECTS")
        elif verdict == "FAIL":
            self.verdict_banner.setObjectName("VerdictBannerFail")
            self.lbl_verdict_main.setText("FAIL  //  DEFECTS DETECTED")
            self.lbl_verdict_sub.setText(
                f"{len(defects)} FAULT{'S' if len(defects) != 1 else ''}")
        else:
            self.verdict_banner.setObjectName("VerdictBannerWarn")
            self.lbl_verdict_main.setText("CANNOT COMPARE")
            self.lbl_verdict_sub.setText("CHECK SETUP")

        self.verdict_banner.style().unpolish(self.verdict_banner)
        self.verdict_banner.style().polish(self.verdict_banner)
        self.lbl_verdict_tag.setText(data["reason"].upper())

        # Telemetry tiles
        missing_cnt = sum(1 for d in defects if d["kind"] == "MISSING")
        extra_cnt = sum(1 for d in defects if d["kind"] == "EXTRA")
        defect_accent = "#3fb950" if len(defects) == 0 else "#f85149"
        self.tile_defects.set_data(
            str(len(defects)),
            f"{missing_cnt} Missing (Red) • {extra_cnt} Extra (Blue)",
            accent=defect_accent,
        )

        q = data["quality"]
        q_accent = "#3fb950" if q >= 0.6 else (
            "#d29922" if q >= 0.35 else "#f85149")
        self.tile_align.set_data(
            f"{q:.2f}", "NCC Score (Good > 0.60)", accent=q_accent)

        sr, st = data["sharpness_ref"], data["sharpness_test"]
        sharp_ok = (sr == 0) or (st >= 0.6 * sr)
        self.tile_sharp.set_data(
            f"{st:.0f}",
            f"Reference: {sr:.0f}" if sr > 0 else "N/A",
            accent="#e6edf3" if sharp_ok else "#d29922",
        )
        self.tile_orient.set_data(
            data["rotation_step"], "Auto-matched orientation")

        # Defect Table
        self.tbl_defects.setRowCount(len(defects))
        for row, d in enumerate(defects):
            x, y, bw, bh = d["box"]
            kind = d["kind"]
            item_idx = QTableWidgetItem(str(row + 1))
            item_kind = QTableWidgetItem(kind)
            item_kind.setForeground(
                QColor("#ff6b6b" if kind == "MISSING" else "#58a6ff"))
            item_pos = QTableWidgetItem(f"{x}, {y}")
            item_sz = QTableWidgetItem(f"{bw}×{bh}px (Δ{d['delta']:.0f})")

            self.tbl_defects.setItem(row, 0, item_idx)
            self.tbl_defects.setItem(row, 1, item_kind)
            self.tbl_defects.setItem(row, 2, item_pos)
            self.tbl_defects.setItem(row, 3, item_sz)

        # Result Image
        has_debug = data.get("debug_img") is not None
        self.btn_toggle_view.setVisible(has_debug)
        self.btn_toggle_view.setChecked(False)
        self.btn_toggle_view.setText("Show Edge Debug")
        self.viewer.set_image(cv_to_pixmap(data["result_img"]))

    def _toggle_result_debug_view(self):
        if not self.last_result_data:
            return
        if self.btn_toggle_view.isChecked() and self.last_result_data.get("debug_img") is not None:
            self.btn_toggle_view.setText("Show Defect Result")
            self.viewer.set_image(cv_to_pixmap(
                self.last_result_data["debug_img"]))
        else:
            self.btn_toggle_view.setText("Show Edge Debug")
            self.viewer.set_image(cv_to_pixmap(
                self.last_result_data["result_img"]))

    def _go_home(self):
        self.stack.setCurrentIndex(0)
        self.lbl_status.setText("Ready — Place next PCB or update reference.")

    # -------------------------------------------------------------- Styling
    def _apply_styles(self):
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #0d1117;
                color: #e6edf3;
                font-family: 'Segoe UI', 'Inter', sans-serif;
                font-size: 13px;
            }
            #TopBar {
                background-color: #0d1117;
                border-bottom: none;
            }
            #BottomBar {
                background-color: #161b22;
                border-top: 1px solid #30363d;
            }
            #BrandTitle {
                font-size: 20px;
                font-weight: 800;
                letter-spacing: 1.5px;
                color: #58a6ff;
            }
            #StatusText {
                color: #8b949e;
                font-size: 12px;
            }
            #Card {
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 12px;
            }
            #SectionLabel {
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 1.2px;
                color: #8b949e;
            }
            #HeroTitle {
                font-size: 32px;
                font-weight: 800;
                color: #f0f6fc;
                line-height: 1.15;
            }
            #HeroSub {
                font-size: 14px;
                color: #8b949e;
                line-height: 1.5;
            }
            #PreviewBox {
                background-color: #0d1117;
                border: 1px dashed #30363d;
                border-radius: 8px;
                color: #6e7681;
            }
            #MutedText {
                color: #8b949e;
                font-size: 12px;
            }
            #BadgeOk {
                background-color: rgba(46, 160, 67, 0.18);
                color: #3fb950;
                border: 1px solid rgba(63, 185, 80, 0.4);
                border-radius: 6px;
                padding: 3px 10px;
                font-size: 11px;
                font-weight: 700;
            }
            #BadgeWarn {
                background-color: rgba(210, 153, 34, 0.18);
                color: #d29922;
                border: 1px solid rgba(210, 153, 34, 0.4);
                border-radius: 6px;
                padding: 3px 10px;
                font-size: 11px;
                font-weight: 700;
            }
            QComboBox {
                background-color: #0d1117;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 5px 10px;
                color: #e6edf3;
            }
            QComboBox:hover {
                border-color: #58a6ff;
            }
            #PrimaryAction {
                background-color: #238636;
                color: #ffffff;
                border: none;
                border-radius: 10px;
                font-size: 15px;
                font-weight: 800;
                letter-spacing: 1px;
            }
            #PrimaryAction:hover {
                background-color: #2ea043;
            }
            #PrimaryAction:disabled {
                background-color: #21262d;
                color: #484f58;
            }
            #SecondaryAction {
                background-color: #21262d;
                color: #f0f6fc;
                border: 1px solid #30363d;
                border-radius: 10px;
                font-size: 14px;
                font-weight: 700;
                letter-spacing: 0.8px;
            }
            #SecondaryAction:hover {
                background-color: #30363d;
                border-color: #8b949e;
            }
            #SecondaryAction:disabled {
                color: #484f58;
            }
            #GhostBtn {
                background-color: transparent;
                color: #8b949e;
                border: 1px solid #30363d;
                border-radius: 8px;
                padding: 8px 12px;
                font-size: 12px;
            }
            #GhostBtn:hover {
                color: #e6edf3;
                border-color: #58a6ff;
            }
            #SmallBtn, #IconBtn {
                background-color: #21262d;
                color: #e6edf3;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 4px 10px;
                font-size: 12px;
            }
            #SmallBtn:hover, #IconBtn:hover {
                border-color: #58a6ff;
            }
            #SmallBtn:checked {
                background-color: #1f6feb;
                border-color: #58a6ff;
            }
            /* Racing Scoreboard Banners */
            #VerdictBannerPass {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #144620, stop:0.65 #1f6f33, stop:1 #2ea043);
                border: 1px solid #3fb950;
                border-radius: 12px;
            }
            #VerdictBannerFail {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #5c181d, stop:0.65 #8e2329, stop:1 #da3633);
                border: 1px solid #f85149;
                border-radius: 12px;
            }
            #VerdictBannerWarn {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #4d3800, stop:0.65 #7d5b00, stop:1 #bb8009);
                border: 1px solid #d29922;
                border-radius: 12px;
            }
            #VerdictTag {
                font-size: 11px;
                font-weight: 800;
                letter-spacing: 1.5px;
                color: rgba(255, 255, 255, 0.85);
            }
            #VerdictMain {
                font-size: 28px;
                font-weight: 900;
                letter-spacing: 1.5px;
                color: #ffffff;
            }
            #VerdictScore {
                font-size: 26px;
                font-weight: 900;
                letter-spacing: 1px;
                color: #ffffff;
                background-color: rgba(0, 0, 0, 0.25);
                padding: 8px 18px;
                border-radius: 8px;
            }
            /* Telemetry Stat Tiles */
            #StatTile {
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 10px;
            }
            #StatTitle {
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 1px;
                color: #8b949e;
            }
            #StatValue {
                font-size: 24px;
                font-weight: 800;
                color: #f0f6fc;
            }
            #StatSub {
                font-size: 11px;
                color: #8b949e;
            }
            /* Defect Table */
            QTableWidget {
                background-color: #0d1117;
                border: 1px solid #30363d;
                border-radius: 6px;
                gridline-color: #21262d;
                font-size: 12px;
            }
            QHeaderView::section {
                background-color: #161b22;
                color: #8b949e;
                border: none;
                border-bottom: 1px solid #30363d;
                padding: 6px;
                font-size: 11px;
                font-weight: 700;
            }
            QProgressBar {
                background-color: #0d1117;
                border: 1px solid #30363d;
                border-radius: 5px;
            }
            QProgressBar::chunk {
                background-color: #58a6ff;
                border-radius: 4px;
            }
            """
        )


def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    win = PCBInspectorWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
