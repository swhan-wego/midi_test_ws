#!/usr/bin/env python3
"""QR 코드 추적 GUI (PyQt5 + OpenCV)

camera_calib_ui.py에서 생성한 캘리브레이션 파일(JSON/NPZ)을 불러와
왜곡 보정 + QR 코드의 3D 위치·자세(pose)를 실시간 추적합니다.

기능:
  - 캘리브레이션 파일 로드 (JSON / NPZ)
  - 라이브 카메라 프리뷰 (왜곡 보정 적용)
  - QR 코드 감지 + 디코딩
  - solvePnP로 QR → 카메라 상대 위치·자세 추정
  - 좌표축 오버레이 (X=빨강, Y=초록, Z=파랑)
  - 추적 결과 실시간 표시 (x, y, z, rx, ry, rz)
  - 추적 로그 / CSV 저장
"""

import os
import sys
import time
import json
import csv
import math
import threading
from typing import Optional, List, Tuple
from datetime import datetime

import cv2
import numpy as np

try:
    from pyzbar import pyzbar as _pyzbar
    _HAS_PYZBAR = True
except ImportError:
    _HAS_PYZBAR = False

try:
    _wechat_det = cv2.wechat_qrcode.WeChatQRCode()
    _HAS_WECHAT = True
except Exception:
    _HAS_WECHAT = False

_HAS_ARUCO_QR = hasattr(cv2, "QRCodeDetectorAruco")

os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QLabel, QSpinBox, QDoubleSpinBox,
    QPushButton, QTextEdit, QComboBox, QSplitter,
    QCheckBox, QScrollArea, QFileDialog, QMessageBox,
    QSizePolicy,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
from PyQt5.QtGui import QFont, QImage, QPixmap


# ── 유틸 ──────────────────────────────────────────────────

def ndarray_to_qpixmap(img_bgr: np.ndarray, max_w: int = 640, max_h: int = 480) -> QPixmap:
    h, w = img_bgr.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    qi = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qi)


def rotation_matrix_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
    """회전 행렬 → 오일러 각도 (rx, ry, rz) degrees"""
    sy = math.sqrt(R[0, 0]**2 + R[1, 0]**2)
    singular = sy < 1e-6
    if not singular:
        rx = math.atan2(R[2, 1], R[2, 2])
        ry = math.atan2(-R[2, 0], sy)
        rz = math.atan2(R[1, 0], R[0, 0])
    else:
        rx = math.atan2(-R[1, 2], R[1, 1])
        ry = math.atan2(-R[2, 0], sy)
        rz = 0
    return math.degrees(rx), math.degrees(ry), math.degrees(rz)


# ── 카메라 스레드 ─────────────────────────────────────────

class CameraThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)

    def __init__(self, cam_idx: int, width: int, height: int):
        super().__init__()
        self.cam_idx = cam_idx
        self.width = width
        self.height = height
        self._stop = threading.Event()

    def run(self):
        cap = cv2.VideoCapture(self.cam_idx)
        if self.width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        while not self._stop.is_set():
            ret, frame = cap.read()
            if ret:
                self.frame_ready.emit(frame)
            time.sleep(0.033)
        cap.release()

    def stop(self):
        self._stop.set()
        self.wait(3000)


# ── QR 감지 스레드 ────────────────────────────────────────

QR_BACKENDS = []
if _HAS_WECHAT:
    QR_BACKENDS.append("WeChat QR (CNN)")
if _HAS_PYZBAR:
    QR_BACKENDS.append("pyzbar (zbar)")
if _HAS_ARUCO_QR:
    QR_BACKENDS.append("OpenCV QRCodeDetectorAruco")
QR_BACKENDS.append("OpenCV QRCodeDetector")


class QRDetectThread(QThread):
    """QR 코드 감지 + pose 추정을 별도 스레드에서 실행"""
    result_ready = pyqtSignal(bool, object, str, object, object)

    def __init__(self):
        super().__init__()
        self._stop = threading.Event()
        self._frame: Optional[np.ndarray] = None
        self._frame_event = threading.Event()
        self._lock = threading.Lock()
        # 캘리브레이션
        self.K: Optional[np.ndarray] = None
        self.D: Optional[np.ndarray] = None
        # QR 물리 크기 (m)
        self.qr_size_m = 0.05
        self.show_axes = True
        self.undistort = True
        # 백엔드 (QR_BACKENDS 첫 번째가 기본)
        self.backend = QR_BACKENDS[0] if QR_BACKENDS else "OpenCV QRCodeDetector"

    def submit_frame(self, frame: np.ndarray):
        with self._lock:
            self._frame = frame
        self._frame_event.set()

    def run(self):
        # 백엔드별 감지기 생성 (스레드 안에서 1회)
        cv_qr = cv2.QRCodeDetector()
        cv_aruco_qr = cv2.QRCodeDetectorAruco() if _HAS_ARUCO_QR else None
        wechat_qr = cv2.wechat_qrcode.WeChatQRCode() if _HAS_WECHAT else None

        while not self._stop.is_set():
            if not self._frame_event.wait(timeout=0.2):
                continue
            self._frame_event.clear()
            with self._lock:
                frame = self._frame
                self._frame = None
            if frame is None:
                continue

            try:
                self._process(frame, cv_qr, cv_aruco_qr, wechat_qr)
            except Exception:
                pass

    # ── 백엔드별 감지 ──────────────────────────────────────

    @staticmethod
    def _detect_cv(gray, detector) -> Tuple[Optional[str], Optional[np.ndarray]]:
        """OpenCV QRCodeDetector / QRCodeDetectorAruco"""
        # detect만 먼저 (디코딩 없이 꼭짓점 탐색)
        found, points = detector.detect(gray)
        if not found or points is None:
            return None, None
        pts = points[0].astype(np.float32) if points.ndim == 3 else points.astype(np.float32)
        if len(pts) < 4:
            return None, None
        pts = pts[:4]
        # decode 시도
        data, _, _ = detector.detectAndDecode(gray)
        if isinstance(data, tuple):
            data = data[0] if data else ""
        if not data:
            data = "(인식됨, 디코딩 실패)"
        return data, pts

    @staticmethod
    def _detect_pyzbar(gray) -> Tuple[Optional[str], Optional[np.ndarray]]:
        """pyzbar (zbar): polygon 꼭짓점 → 4점 반환"""
        results = _pyzbar.decode(gray)
        for r in results:
            if r.type == "QRCODE" and r.polygon and len(r.polygon) >= 4:
                pts = np.array(
                    [[p.x, p.y] for p in r.polygon[:4]], dtype=np.float32
                )
                return r.data.decode("utf-8", errors="replace"), pts
        return None, None

    @staticmethod
    def _detect_wechat(gray, detector) -> Tuple[Optional[str], Optional[np.ndarray]]:
        """WeChat QR (CNN 기반)"""
        texts, points_list = detector.detectAndDecode(gray)
        if not texts or len(texts) == 0:
            return None, None
        data = texts[0] if texts[0] else "(인식됨, 디코딩 실패)"
        if points_list is not None and len(points_list) > 0:
            pts = points_list[0].reshape(-1, 2).astype(np.float32)
            if len(pts) >= 4:
                return data, pts[:4]
        return None, None

    # ── 백엔드별 감지 실행 ────────────────────────────────

    def _run_backend(self, gray, backend, cv_qr, cv_aruco_qr, wechat_qr):
        if backend == "OpenCV QRCodeDetector":
            return self._detect_cv(gray, cv_qr)
        elif backend == "OpenCV QRCodeDetectorAruco" and cv_aruco_qr:
            return self._detect_cv(gray, cv_aruco_qr)
        elif backend == "pyzbar (zbar)" and _HAS_PYZBAR:
            return self._detect_pyzbar(gray)
        elif backend == "WeChat QR (CNN)" and wechat_qr:
            return self._detect_wechat(gray, wechat_qr)
        return None, None

    # ── 메인 처리 ──────────────────────────────────────────

    def _process(self, frame, cv_qr, cv_aruco_qr, wechat_qr):
        draw = frame.copy()

        # 왜곡 보정
        if self.undistort and self.K is not None and self.D is not None:
            draw = cv2.undistort(draw, self.K, self.D)

        gray = cv2.cvtColor(draw, cv2.COLOR_BGR2GRAY)
        backend = self.backend

        # 1차 시도: 원본 grayscale
        data, pts = self._run_backend(gray, backend, cv_qr, cv_aruco_qr, wechat_qr)

        # 2차 시도: CLAHE (대비 향상)
        if data is None:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            data, pts = self._run_backend(enhanced, backend, cv_qr, cv_aruco_qr, wechat_qr)

        # 3차 시도: 2배 업스케일 + 샤프닝
        if data is None:
            h, w = gray.shape
            upscaled = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
            kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
            sharp = cv2.filter2D(upscaled, -1, kernel)
            data, pts_up = self._run_backend(sharp, backend, cv_qr, cv_aruco_qr, wechat_qr)
            # 좌표를 원본 스케일로 되돌림
            if pts_up is not None:
                pts = pts_up / 2.0

        if data is None or pts is None or len(pts) < 4:
            self.result_ready.emit(False, draw, "", None, None)
            return

        # QR 테두리
        for i in range(len(pts)):
            p1 = tuple(pts[i].astype(int))
            p2 = tuple(pts[(i + 1) % len(pts)].astype(int))
            cv2.line(draw, p1, p2, (0, 255, 0), 3)

        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        cv2.putText(draw, data, (cx - 40, cy - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        tvec = None
        euler = None

        # Pose 추정
        if self.K is not None and self.D is not None:
            half = self.qr_size_m / 2.0
            obj_pts = np.array([
                [-half,  half, 0],
                [ half,  half, 0],
                [ half, -half, 0],
                [-half, -half, 0],
            ], dtype=np.float32)

            success, rvec, tvec_pnp = cv2.solvePnP(
                obj_pts, pts[:4], self.K, np.zeros(5),
                flags=cv2.SOLVEPNP_IPPE_SQUARE
            )

            if success:
                tvec = tvec_pnp.flatten()
                R, _ = cv2.Rodrigues(rvec)
                euler = rotation_matrix_to_euler(R)

                if self.show_axes:
                    cv2.drawFrameAxes(draw, self.K, np.zeros(5),
                                      rvec, tvec_pnp, self.qr_size_m * 0.7, 3)

                dist_m = np.linalg.norm(tvec)
                cv2.putText(draw, f"{dist_m*100:.1f}cm",
                            (cx - 30, cy + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        self.result_ready.emit(True, draw, data, tvec, euler)

    def stop(self):
        self._stop.set()
        self._frame_event.set()
        self.wait(3000)


# ── 메인 UI ───────────────────────────────────────────────

class QRTrackerUI(QMainWindow):
    log_signal = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("QR 코드 추적")
        self.setMinimumSize(1100, 700)
        self.resize(1300, 800)

        self._cam_thread: Optional[CameraThread] = None
        self._detect_thread: Optional[QRDetectThread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()

        # 캘리브레이션
        self._K: Optional[np.ndarray] = None
        self._D: Optional[np.ndarray] = None
        self._calib_loaded = False

        # 최신 감지 오버레이
        self._det_overlay: Optional[np.ndarray] = None

        # CSV 로깅
        self._csv_file = None
        self._csv_writer = None
        self._csv_logging = False

        self.log_signal.connect(self._append_log)
        self._init_ui()

    # ── UI ─────────────────────────────────────────────────

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        hsplit = QSplitter(Qt.Horizontal)
        root.addWidget(hsplit)

        # 왼쪽 패널
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.setSpacing(6)
        left_lay.addWidget(self._build_calib_group())
        left_lay.addWidget(self._build_camera_group())
        left_lay.addWidget(self._build_qr_group())
        left_lay.addWidget(self._build_pose_display_group())
        left_lay.addWidget(self._build_logging_group())
        left_lay.addStretch()
        left_scroll.setWidget(left_w)
        left_scroll.setMinimumWidth(280)
        left_scroll.setMaximumWidth(340)
        hsplit.addWidget(left_scroll)

        # 오른쪽 패널
        right_w = QWidget()
        right_lay = QVBoxLayout(right_w)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(4)

        self.preview_label = QLabel("카메라를 시작하세요")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet("background: #1a1a1a; color: #aaa; font-size: 14px;")
        self.preview_label.setMinimumSize(640, 480)
        self.preview_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right_lay.addWidget(self.preview_label)

        self.detect_status_label = QLabel("")
        self.detect_status_label.setAlignment(Qt.AlignCenter)
        self.detect_status_label.setStyleSheet("font-size: 13px; font-weight: bold; padding: 4px;")
        right_lay.addWidget(self.detect_status_label)

        log_group = QGroupBox("로그")
        log_lay = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(120)
        self.log_text.setFont(QFont("Monospace", 9))
        log_lay.addWidget(self.log_text)
        right_lay.addWidget(log_group)

        hsplit.addWidget(right_w)
        hsplit.setStretchFactor(0, 0)
        hsplit.setStretchFactor(1, 1)

    # ── 그룹 빌더들 ────────────────────────────────────────

    def _build_calib_group(self):
        g = QGroupBox("캘리브레이션 파일")
        lay = QVBoxLayout(g)

        self.btn_load_json = QPushButton("JSON 불러오기")
        self.btn_load_json.setStyleSheet(
            "font-weight: bold; padding: 8px; background-color: #e67e22; color: white;"
        )
        self.btn_load_json.clicked.connect(self._on_load_json)
        lay.addWidget(self.btn_load_json)

        self.btn_load_npz = QPushButton("NPZ 불러오기")
        self.btn_load_npz.setStyleSheet("padding: 8px;")
        self.btn_load_npz.clicked.connect(self._on_load_npz)
        lay.addWidget(self.btn_load_npz)

        self.calib_status = QLabel("● 미로드")
        self.calib_status.setStyleSheet("color: gray; font-weight: bold;")
        lay.addWidget(self.calib_status)

        self.calib_info = QLabel("")
        self.calib_info.setStyleSheet("color: #555; font-size: 10px;")
        self.calib_info.setWordWrap(True)
        lay.addWidget(self.calib_info)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_camera_group(self):
        g = QGroupBox("카메라")
        grid = QGridLayout(g)

        grid.addWidget(QLabel("인덱스:"), 0, 0)
        self.cam_combo = QComboBox()
        self.cam_combo.addItems([str(i) for i in range(4)])
        grid.addWidget(self.cam_combo, 0, 1)

        grid.addWidget(QLabel("해상도:"), 1, 0)
        self.res_combo = QComboBox()
        self.res_combo.addItems(["기본", "640x480", "1280x720", "1920x1080"])
        grid.addWidget(self.res_combo, 1, 1)

        self.btn_cam_start = QPushButton("시작")
        self.btn_cam_start.setStyleSheet(
            "font-weight: bold; padding: 6px; background-color: #2ecc71; color: white;"
        )
        self.btn_cam_start.clicked.connect(self._on_cam_start)
        grid.addWidget(self.btn_cam_start, 2, 0)

        self.btn_cam_stop = QPushButton("중지")
        self.btn_cam_stop.clicked.connect(self._on_cam_stop)
        self.btn_cam_stop.setEnabled(False)
        grid.addWidget(self.btn_cam_stop, 2, 1)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_qr_group(self):
        g = QGroupBox("QR 코드 설정")
        lay = QVBoxLayout(g)

        # 감지 백엔드 선택
        be_row = QHBoxLayout()
        be_row.addWidget(QLabel("감지 엔진:"))
        self.backend_combo = QComboBox()
        self.backend_combo.addItems(QR_BACKENDS)
        self.backend_combo.setToolTip(
            "OpenCV QRCodeDetector — 기본, 가벼움\n"
            "OpenCV QRCodeDetectorAruco — ArUco 기반, 기울어진 QR에 강함\n"
            "pyzbar (zbar) — 감지율 높음, 다양한 바코드\n"
            "WeChat QR (CNN) — 가장 강건함, 흐리거나 먼 QR"
        )
        be_row.addWidget(self.backend_combo)
        lay.addLayout(be_row)

        # 가용 여부 안내
        avail = []
        if not _HAS_ARUCO_QR:
            avail.append("QRCodeDetectorAruco: 미지원")
        if not _HAS_PYZBAR:
            avail.append("pyzbar: pip install pyzbar")
        if not _HAS_WECHAT:
            avail.append("WeChat QR: opencv-contrib 필요")
        if avail:
            note = QLabel("  ".join(avail))
            note.setStyleSheet("color: #999; font-size: 9px;")
            note.setWordWrap(True)
            lay.addWidget(note)

        sz_row = QHBoxLayout()
        sz_row.addWidget(QLabel("QR 크기(mm):"))
        self.qr_size_spin = QDoubleSpinBox()
        self.qr_size_spin.setRange(5.0, 500.0)
        self.qr_size_spin.setValue(50.0)
        self.qr_size_spin.setDecimals(1)
        self.qr_size_spin.setToolTip(
            "QR 코드 한 변의 실제 길이 (mm)\n"
            "pose 추정(거리/각도)에 필요합니다."
        )
        sz_row.addWidget(self.qr_size_spin)
        lay.addLayout(sz_row)

        self.undistort_check = QCheckBox("왜곡 보정 적용")
        self.undistort_check.setChecked(True)
        lay.addWidget(self.undistort_check)

        self.axes_check = QCheckBox("좌표축 표시")
        self.axes_check.setChecked(True)
        lay.addWidget(self.axes_check)

        # 카메라 회전
        rot_row = QHBoxLayout()
        rot_row.addWidget(QLabel("회전:"))
        self.rotate_combo = QComboBox()
        self.rotate_combo.addItems(["없음", "180°", "90° CW", "90° CCW"])
        self.rotate_combo.setToolTip("카메라가 뒤집혀 있으면 180° 선택")
        rot_row.addWidget(self.rotate_combo)
        lay.addLayout(rot_row)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_pose_display_group(self):
        g = QGroupBox("추적 결과")
        grid = QGridLayout(g)

        labels = ["X (mm)", "Y (mm)", "Z (mm)", "RX (°)", "RY (°)", "RZ (°)"]
        self._pose_labels = []
        for i, name in enumerate(labels):
            row, col = divmod(i, 3)
            lbl_name = QLabel(name)
            lbl_name.setStyleSheet("font-weight: bold;")
            grid.addWidget(lbl_name, row * 2, col)
            lbl_val = QLabel("---")
            lbl_val.setStyleSheet(
                "font-family: monospace; font-size: 14px; font-weight: bold; "
                "color: #2c3e50; min-width: 70px;"
            )
            lbl_val.setAlignment(Qt.AlignCenter)
            grid.addWidget(lbl_val, row * 2 + 1, col)
            self._pose_labels.append(lbl_val)

        self.qr_data_label = QLabel("데이터: ---")
        self.qr_data_label.setStyleSheet("font-weight: bold; color: #8e44ad;")
        self.qr_data_label.setWordWrap(True)
        grid.addWidget(self.qr_data_label, 4, 0, 1, 3)

        self.dist_label = QLabel("거리: ---")
        self.dist_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #e67e22;")
        self.dist_label.setAlignment(Qt.AlignCenter)
        grid.addWidget(self.dist_label, 5, 0, 1, 3)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_logging_group(self):
        g = QGroupBox("CSV 로깅")
        lay = QVBoxLayout(g)

        self.btn_csv_start = QPushButton("CSV 로깅 시작")
        self.btn_csv_start.setStyleSheet("padding: 6px;")
        self.btn_csv_start.clicked.connect(self._on_csv_start)
        lay.addWidget(self.btn_csv_start)

        self.btn_csv_stop = QPushButton("CSV 로깅 중지")
        self.btn_csv_stop.setStyleSheet("padding: 6px;")
        self.btn_csv_stop.clicked.connect(self._on_csv_stop)
        self.btn_csv_stop.setEnabled(False)
        lay.addWidget(self.btn_csv_stop)

        self.csv_status = QLabel("")
        self.csv_status.setStyleSheet("color: #555; font-size: 10px;")
        lay.addWidget(self.csv_status)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    # ── 캘리브레이션 로드 ──────────────────────────────────

    def _apply_calib(self, K: np.ndarray, D: np.ndarray, source: str):
        self._K = K
        self._D = D
        self._calib_loaded = True
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        self.calib_status.setText("● 로드됨")
        self.calib_status.setStyleSheet("color: #27ae60; font-weight: bold;")
        self.calib_info.setText(
            f"fx={fx:.1f}  fy={fy:.1f}\n"
            f"cx={cx:.1f}  cy={cy:.1f}\n"
            f"D={D.flatten()[:5].tolist()}\n"
            f"소스: {source}"
        )
        self.log(f"캘리브레이션 로드: {source}")

    def _on_load_json(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "캘리브레이션 JSON", "", "JSON (*.json)"
        )
        if not path:
            return
        try:
            with open(path, "r") as f:
                data = json.load(f)
            K = np.array(data["camera_matrix"], dtype=np.float64)
            D = np.array(data["dist_coeffs"], dtype=np.float64)
            self._apply_calib(K, D, os.path.basename(path))
        except Exception as e:
            QMessageBox.critical(self, "오류", f"JSON 로드 실패:\n{e}")

    def _on_load_npz(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "캘리브레이션 NPZ", "", "NPZ (*.npz)"
        )
        if not path:
            return
        try:
            data = np.load(path)
            K = data["camera_matrix"]
            D = data["dist_coeffs"]
            self._apply_calib(K, D, os.path.basename(path))
        except Exception as e:
            QMessageBox.critical(self, "오류", f"NPZ 로드 실패:\n{e}")

    # ── 카메라 ─────────────────────────────────────────────

    def _on_cam_start(self):
        cam_idx = int(self.cam_combo.currentText())
        res_text = self.res_combo.currentText()
        if "x" in res_text.lower():
            parts = res_text.lower().split("x")
            w, h = int(parts[0]), int(parts[1])
        else:
            w, h = 0, 0

        if self._cam_thread and self._cam_thread.isRunning():
            self._cam_thread.stop()
        if self._detect_thread and self._detect_thread.isRunning():
            self._detect_thread.stop()

        # 감지 스레드
        self._detect_thread = QRDetectThread()
        self._detect_thread.result_ready.connect(self._on_detect_result)
        self._sync_detect_params()
        self._detect_thread.start()

        # 카메라 스레드
        self._cam_thread = CameraThread(cam_idx, w, h)
        self._cam_thread.frame_ready.connect(self._on_frame)
        self._cam_thread.start()

        self.btn_cam_start.setEnabled(False)
        self.btn_cam_stop.setEnabled(True)
        self.log(f"카메라 {cam_idx} 시작")

    def _on_cam_stop(self):
        if self._cam_thread:
            self._cam_thread.stop()
            self._cam_thread = None
        if self._detect_thread:
            self._detect_thread.stop()
            self._detect_thread = None
        self.btn_cam_start.setEnabled(True)
        self.btn_cam_stop.setEnabled(False)
        self.preview_label.setText("카메라를 시작하세요")
        self.preview_label.setPixmap(QPixmap())
        self.log("카메라 중지")

    def _sync_detect_params(self):
        dt = self._detect_thread
        if dt is None:
            return
        dt.K = self._K
        dt.D = self._D
        dt.qr_size_m = self.qr_size_spin.value() / 1000.0
        dt.show_axes = self.axes_check.isChecked()
        dt.undistort = self.undistort_check.isChecked()
        dt.backend = self.backend_combo.currentText()

    # ── 프레임 처리 ────────────────────────────────────────

    def _apply_rotation(self, frame: np.ndarray) -> np.ndarray:
        rot = self.rotate_combo.currentText()
        if rot == "180°":
            return cv2.rotate(frame, cv2.ROTATE_180)
        elif rot == "90° CW":
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rot == "90° CCW":
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def _on_frame(self, frame: np.ndarray):
        frame = self._apply_rotation(frame)

        with self._frame_lock:
            self._latest_frame = frame.copy()

        # 프리뷰: 최신 감지 오버레이가 있으면 그것, 없으면 원본
        if self._det_overlay is not None and self._det_overlay.shape == frame.shape:
            draw = self._det_overlay
        else:
            draw = frame
            if (self.undistort_check.isChecked()
                    and self._K is not None and self._D is not None):
                draw = cv2.undistort(draw, self._K, self._D)

        pw = self.preview_label.width()
        ph = self.preview_label.height()
        self.preview_label.setPixmap(ndarray_to_qpixmap(draw, pw, ph))

        # 감지 스레드에 제출
        if self._detect_thread:
            self._sync_detect_params()
            self._detect_thread.submit_frame(frame)

    # ── 감지 결과 ──────────────────────────────────────────

    def _on_detect_result(self, found: bool, overlay, data_str: str,
                          tvec, euler):
        self._det_overlay = overlay

        if found:
            self.detect_status_label.setText(f"✔ QR 감지: {data_str}")
            self.detect_status_label.setStyleSheet(
                "color: #27ae60; font-size: 13px; font-weight: bold;"
            )
            self.qr_data_label.setText(f"데이터: {data_str}")

            if tvec is not None and euler is not None:
                # mm 단위로 표시
                vals = [tvec[0]*1000, tvec[1]*1000, tvec[2]*1000,
                        euler[0], euler[1], euler[2]]
                for i, v in enumerate(vals):
                    self._pose_labels[i].setText(f"{v:.1f}")
                dist_mm = np.linalg.norm(tvec) * 1000
                self.dist_label.setText(f"거리: {dist_mm:.1f} mm")

                # CSV 로깅
                if self._csv_logging and self._csv_writer:
                    self._csv_writer.writerow([
                        datetime.now().isoformat(timespec='milliseconds'),
                        data_str,
                        f"{tvec[0]*1000:.2f}", f"{tvec[1]*1000:.2f}", f"{tvec[2]*1000:.2f}",
                        f"{euler[0]:.2f}", f"{euler[1]:.2f}", f"{euler[2]:.2f}",
                        f"{np.linalg.norm(tvec)*1000:.2f}",
                    ])
            else:
                for lbl in self._pose_labels:
                    lbl.setText("---")
                self.dist_label.setText("거리: --- (캘리브레이션 필요)")
        else:
            self.detect_status_label.setText("✘ QR 미감지")
            self.detect_status_label.setStyleSheet(
                "color: #e74c3c; font-size: 13px; font-weight: bold;"
            )

    # ── CSV 로깅 ───────────────────────────────────────────

    def _on_csv_start(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "CSV 저장", f"qr_track_{datetime.now():%Y%m%d_%H%M%S}.csv",
            "CSV (*.csv)"
        )
        if not path:
            return
        try:
            self._csv_file = open(path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow([
                "timestamp", "qr_data",
                "x_mm", "y_mm", "z_mm",
                "rx_deg", "ry_deg", "rz_deg",
                "distance_mm",
            ])
            self._csv_logging = True
            self.btn_csv_start.setEnabled(False)
            self.btn_csv_stop.setEnabled(True)
            self.csv_status.setText(f"기록 중: {os.path.basename(path)}")
            self.log(f"CSV 로깅 시작: {path}")
        except Exception as e:
            QMessageBox.critical(self, "오류", f"CSV 파일 열기 실패:\n{e}")

    def _on_csv_stop(self):
        self._csv_logging = False
        if self._csv_file:
            self._csv_file.close()
            self._csv_file = None
        self._csv_writer = None
        self.btn_csv_start.setEnabled(True)
        self.btn_csv_stop.setEnabled(False)
        self.csv_status.setText("")
        self.log("CSV 로깅 중지")

    # ── 로그 ───────────────────────────────────────────────

    def log(self, msg: str):
        self.log_signal.emit(msg)

    def _append_log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{ts}] {msg}")
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )

    # ── 종료 ───────────────────────────────────────────────

    def closeEvent(self, event):
        self._on_csv_stop()
        if self._detect_thread:
            self._detect_thread.stop()
        if self._cam_thread:
            self._cam_thread.stop()
        event.accept()


# ── 진입점 ────────────────────────────────────────────────

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = QRTrackerUI()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
