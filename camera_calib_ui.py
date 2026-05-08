#!/usr/bin/env python3
"""카메라 내부 파라미터 캘리브레이션 GUI (PyQt5 + OpenCV)

지원 패턴:
  - 체스보드 (Chessboard)
  - ChArUco 보드

기능:
  - 라이브 프리뷰 + 패턴 자동 감지 오버레이
  - 패턴이 충분히 안정될 때 자동 캡처 (또는 수동)
  - calibrateCamera 실행 → K, D, RMS 오차 표시
  - 왜곡 보정 프리뷰 토글
  - 결과를 JSON / NumPy npz 파일로 저장
  - 캘리브레이션 보드 이미지 생성(저장/출력용)
"""

import os
import sys
import math
import time
import json
import threading
import copy
from pathlib import Path
from typing import Optional, List, Tuple

import cv2
import numpy as np

# cv2 임포트 시 QT_QPA_PLATFORM_PLUGIN_PATH 를 자체 번들 경로로 설정함.
# PyQt5가 이 경로의 xcb 플러그인을 로드하면 버전 불일치로 crash 발생.
# cv2 임포트 후, PyQt5 임포트 전에 제거해야 함.
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QLabel, QSpinBox, QDoubleSpinBox,
    QPushButton, QTextEdit, QComboBox, QSplitter,
    QCheckBox, QScrollArea, QFileDialog, QMessageBox,
    QTabWidget, QSizePolicy, QFrame,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread
from PyQt5.QtGui import QFont, QImage, QPixmap, QColor


# ── 상수 ──────────────────────────────────────────────────

ARUCO_DICTS = {
    "DICT_4X4_50":   cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100":  cv2.aruco.DICT_4X4_100,
    "DICT_5X5_50":   cv2.aruco.DICT_5X5_50,
    "DICT_6X6_50":   cv2.aruco.DICT_6X6_50,
}

# ── 유틸 ──────────────────────────────────────────────────

def ndarray_to_qpixmap(img_bgr: np.ndarray, max_w: int = 640, max_h: int = 480) -> QPixmap:
    """BGR ndarray → QPixmap (비율 유지 축소)"""
    h, w = img_bgr.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    qi = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qi)


# ── 카메라 읽기 스레드 ────────────────────────────────────────

class CameraThread(QThread):
    """카메라 프레임을 별도 스레드에서 읽어 시그널로 전달"""
    frame_ready = pyqtSignal(np.ndarray)

    def __init__(self, cam_idx: int, width: int, height: int):
        super().__init__()
        self.cam_idx = cam_idx
        self.width = width
        self.height = height
        self._stop = threading.Event()
        self.cap: Optional[cv2.VideoCapture] = None

    def run(self):
        self.cap = cv2.VideoCapture(self.cam_idx)
        if self.width > 0:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        while not self._stop.is_set():
            ret, frame = self.cap.read()
            if ret:
                self.frame_ready.emit(frame)
            time.sleep(0.033)  # ~30fps
        self.cap.release()
        self.cap = None

    def stop(self):
        self._stop.set()
        self.wait(3000)


# ── 패턴 감지 스레드 ─────────────────────────────────────────

class DetectThread(QThread):
    """패턴 감지를 별도 스레드에서 실행 (무거운 findChessboardCorners 등)"""
    result_ready = pyqtSignal(bool, object, object)  # found, draw_overlay, (obj_pts, img_pts)

    def __init__(self):
        super().__init__()
        self._stop = threading.Event()
        self._frame: Optional[np.ndarray] = None
        self._frame_event = threading.Event()
        self._lock = threading.Lock()
        # 감지 설정 — 메인 스레드에서 업데이트
        self.pattern_idx = 0
        self.chess_cols = 7    # 칸 수 (내부 코너 = 칸-1)
        self.chess_rows = 9
        self.chess_sq_mm = 25.0
        self.charuco_cols = 7
        self.charuco_rows = 5
        self.charuco_sq_mm = 40.0
        self.charuco_mk_mm = 30.0
        self.aruco_dict_id = cv2.aruco.DICT_4X4_50
        self.show_overlay = True

    def submit_frame(self, frame: np.ndarray):
        """감지할 프레임 제출 (이전 프레임 미처리 시 덮어씀)"""
        with self._lock:
            self._frame = frame
        self._frame_event.set()

    def run(self):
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
                found, overlay, pts = self._detect(frame)
                if not self._stop.is_set():
                    self.result_ready.emit(found, overlay, pts)
            except Exception:
                pass

    def _detect(self, frame: np.ndarray):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        draw = frame.copy()

        if self.pattern_idx == 0:
            return self._detect_chessboard(gray, draw)
        else:
            return self._detect_charuco(gray, draw)

    def _detect_chessboard(self, gray, draw):
        # 칸 수 → 내부 코너 수 (칸-1)
        inner_cols = self.chess_cols - 1
        inner_rows = self.chess_rows - 1
        flags = (cv2.CALIB_CB_ADAPTIVE_THRESH
                 | cv2.CALIB_CB_NORMALIZE_IMAGE
                 | cv2.CALIB_CB_FAST_CHECK)
        found, corners = cv2.findChessboardCorners(gray, (inner_cols, inner_rows), flags)
        if found:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            if self.show_overlay:
                cv2.drawChessboardCorners(draw, (inner_cols, inner_rows), corners, found)
            obj = np.zeros((inner_rows * inner_cols, 3), np.float32)
            obj[:, :2] = np.mgrid[0:inner_cols, 0:inner_rows].T.reshape(-1, 2) * (self.chess_sq_mm / 1000.0)
            return True, draw, (obj, corners.reshape(-1, 2))
        return False, draw, None

    def _detect_charuco(self, gray, draw):
        aruco_dict = cv2.aruco.getPredefinedDictionary(self.aruco_dict_id)
        sq_m = self.charuco_sq_mm / 1000.0
        mk_m = self.charuco_mk_mm / 1000.0
        board = cv2.aruco.CharucoBoard(
            (self.charuco_cols, self.charuco_rows), sq_m, mk_m, aruco_dict)
        detector_params = cv2.aruco.DetectorParameters()
        aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, detector_params)
        m_corners, m_ids, _ = aruco_detector.detectMarkers(gray)
        if m_ids is None or len(m_ids) < 4:
            return False, draw, None

        if self.show_overlay:
            cv2.aruco.drawDetectedMarkers(draw, m_corners, m_ids)

        charuco_detector = cv2.aruco.CharucoDetector(board)
        ch_corners, ch_ids, _, _ = charuco_detector.detectBoard(gray, m_corners, m_ids)
        if ch_corners is None or len(ch_corners) < 6:
            return False, draw, None
        if self.show_overlay:
            cv2.aruco.drawDetectedCornersCharuco(draw, ch_corners, ch_ids)

        obj_pts, img_pts = board.matchImagePoints(ch_corners, ch_ids)
        if obj_pts is None or len(obj_pts) < 6:
            return False, draw, None
        return True, draw, (obj_pts, img_pts)

    def stop(self):
        self._stop.set()
        self._frame_event.set()   # unblock wait
        self.wait(3000)


# ── 메인 UI ───────────────────────────────────────────────

class CameraCalibUI(QMainWindow):
    log_signal = pyqtSignal(str)
    calib_done_signal = pyqtSignal(float, object, object)  # rms, K, D

    def __init__(self):
        super().__init__()
        self.setWindowTitle("카메라 캘리브레이션")
        self.setMinimumSize(1200, 750)
        self.resize(1400, 850)

        self._cam_thread: Optional[CameraThread] = None
        self._detect_thread: Optional[DetectThread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()

        # 최신 감지 결과 (오버레이용)
        self._det_found = False
        self._det_overlay: Optional[np.ndarray] = None
        self._det_pts = None  # (obj_pts, img_pts) or None

        # 캡처된 데이터
        self._obj_points: List[np.ndarray] = []   # 3D 점
        self._img_points: List[np.ndarray] = []   # 2D 점
        self._img_size: Optional[Tuple[int, int]] = None

        # 캘리브레이션 결과
        self._K: Optional[np.ndarray] = None
        self._D: Optional[np.ndarray] = None
        self._rms: float = -1.0

        # 자동 캡처용
        self._last_capture_time = 0.0

        self.log_signal.connect(self._append_log)
        self.calib_done_signal.connect(self._show_results)
        self._init_ui()

    # ── UI 구성 ────────────────────────────────────────────

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        hsplit = QSplitter(Qt.Horizontal)
        root.addWidget(hsplit)

        # 왼쪽: 설정 패널
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.setSpacing(6)
        left_lay.addWidget(self._build_camera_group())
        left_lay.addWidget(self._build_pattern_group())
        left_lay.addWidget(self._build_capture_group())
        left_lay.addWidget(self._build_calib_group())
        left_lay.addWidget(self._build_board_gen_group())
        left_lay.addStretch()
        left_scroll.setWidget(left_w)
        left_scroll.setMinimumWidth(270)
        left_scroll.setMaximumWidth(330)
        hsplit.addWidget(left_scroll)

        # 오른쪽: 프리뷰 + 결과 탭
        right_w = QWidget()
        right_lay = QVBoxLayout(right_w)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(4)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_preview_tab(), "라이브 프리뷰")
        self.tabs.addTab(self._build_result_tab(), "캘리브레이션 결과")
        right_lay.addWidget(self.tabs)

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

    # ── 설정 그룹들 ────────────────────────────────────────

    def _build_camera_group(self):
        g = QGroupBox("카메라")
        grid = QGridLayout(g)

        grid.addWidget(QLabel("인덱스:"), 0, 0)
        self.cam_combo = QComboBox()
        self.cam_combo.addItems([str(i) for i in range(4)])
        grid.addWidget(self.cam_combo, 0, 1)

        grid.addWidget(QLabel("해상도:"), 1, 0)
        self.res_combo = QComboBox()
        self.res_combo.addItems([
            "기본 (변경 없음)", "640x480", "1280x720", "1920x1080"
        ])
        grid.addWidget(self.res_combo, 1, 1)

        self.btn_cam_start = QPushButton("카메라 시작")
        self.btn_cam_start.setStyleSheet(
            "font-weight: bold; padding: 8px; background-color: #2ecc71; color: white;"
        )
        self.btn_cam_start.clicked.connect(self._on_cam_start)
        grid.addWidget(self.btn_cam_start, 2, 0)

        self.btn_cam_stop = QPushButton("카메라 중지")
        self.btn_cam_stop.setStyleSheet("padding: 8px;")
        self.btn_cam_stop.clicked.connect(self._on_cam_stop)
        self.btn_cam_stop.setEnabled(False)
        grid.addWidget(self.btn_cam_stop, 2, 1)

        self.cam_status = QLabel("● 중지")
        self.cam_status.setStyleSheet("color: gray; font-weight: bold;")
        grid.addWidget(self.cam_status, 3, 0, 1, 2)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_pattern_group(self):
        g = QGroupBox("캘리브레이션 패턴")
        lay = QVBoxLayout(g)

        # 패턴 타입
        type_row = QHBoxLayout()
        type_row.addWidget(QLabel("타입:"))
        self.pattern_combo = QComboBox()
        self.pattern_combo.addItems(["체스보드 (Chessboard)", "ChArUco 보드"])
        self.pattern_combo.currentIndexChanged.connect(self._on_pattern_changed)
        type_row.addWidget(self.pattern_combo)
        lay.addLayout(type_row)

        # 체스보드 설정
        self.chess_widget = QWidget()
        chess_grid = QGridLayout(self.chess_widget)
        chess_grid.setContentsMargins(0, 0, 0, 0)
        chess_grid.addWidget(QLabel("칸 수 (열×행):"), 0, 0, 1, 2)
        chess_grid.addWidget(QLabel("열:"), 1, 0)
        self.chess_cols = QSpinBox()
        self.chess_cols.setRange(3, 20)
        self.chess_cols.setValue(7)
        self.chess_cols.setToolTip("가로 방향 정사각형 칸 수")
        chess_grid.addWidget(self.chess_cols, 1, 1)
        chess_grid.addWidget(QLabel("행:"), 2, 0)
        self.chess_rows = QSpinBox()
        self.chess_rows.setRange(3, 20)
        self.chess_rows.setValue(9)
        self.chess_rows.setToolTip("세로 방향 정사각형 칸 수")
        chess_grid.addWidget(self.chess_rows, 2, 1)
        chess_grid.addWidget(QLabel("정사각형 크기(mm):"), 3, 0)
        self.chess_sq = QDoubleSpinBox()
        self.chess_sq.setRange(1.0, 200.0)
        self.chess_sq.setValue(25.0)
        self.chess_sq.setDecimals(1)
        chess_grid.addWidget(self.chess_sq, 3, 1)
        lay.addWidget(self.chess_widget)

        # ChArUco 설정
        self.charuco_widget = QWidget()
        charuco_grid = QGridLayout(self.charuco_widget)
        charuco_grid.setContentsMargins(0, 0, 0, 0)
        charuco_grid.addWidget(QLabel("열×행 (사각형 수):"), 0, 0, 1, 2)
        charuco_grid.addWidget(QLabel("열:"), 1, 0)
        self.charuco_cols = QSpinBox()
        self.charuco_cols.setRange(3, 20)
        self.charuco_cols.setValue(7)
        charuco_grid.addWidget(self.charuco_cols, 1, 1)
        charuco_grid.addWidget(QLabel("행:"), 2, 0)
        self.charuco_rows = QSpinBox()
        self.charuco_rows.setRange(3, 20)
        self.charuco_rows.setValue(5)
        charuco_grid.addWidget(self.charuco_rows, 2, 1)
        charuco_grid.addWidget(QLabel("사각형 크기(mm):"), 3, 0)
        self.charuco_sq = QDoubleSpinBox()
        self.charuco_sq.setRange(1.0, 200.0)
        self.charuco_sq.setValue(40.0)
        self.charuco_sq.setDecimals(1)
        charuco_grid.addWidget(self.charuco_sq, 3, 1)
        charuco_grid.addWidget(QLabel("마커 크기(mm):"), 4, 0)
        self.charuco_mk = QDoubleSpinBox()
        self.charuco_mk.setRange(1.0, 200.0)
        self.charuco_mk.setValue(30.0)
        self.charuco_mk.setDecimals(1)
        charuco_grid.addWidget(self.charuco_mk, 4, 1)
        charuco_grid.addWidget(QLabel("ArUco 사전:"), 5, 0)
        self.aruco_dict_combo = QComboBox()
        self.aruco_dict_combo.addItems(list(ARUCO_DICTS.keys()))
        charuco_grid.addWidget(self.aruco_dict_combo, 5, 1)
        self.charuco_widget.setVisible(False)
        lay.addWidget(self.charuco_widget)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_capture_group(self):
        g = QGroupBox("캡처")
        lay = QVBoxLayout(g)

        self.detect_check = QCheckBox("패턴 감지 오버레이 표시")
        self.detect_check.setChecked(True)
        lay.addWidget(self.detect_check)

        self.auto_cap_check = QCheckBox("패턴 안정 시 자동 캡처")
        self.auto_cap_check.setChecked(True)
        lay.addWidget(self.auto_cap_check)

        interval_row = QHBoxLayout()
        interval_row.addWidget(QLabel("자동 캡처 간격(s):"))
        self.auto_interval_spin = QDoubleSpinBox()
        self.auto_interval_spin.setRange(0.5, 10.0)
        self.auto_interval_spin.setValue(2.0)
        self.auto_interval_spin.setDecimals(1)
        interval_row.addWidget(self.auto_interval_spin)
        lay.addLayout(interval_row)

        self.btn_capture = QPushButton("지금 캡처")
        self.btn_capture.setStyleSheet(
            "font-weight: bold; padding: 8px; background-color: #9b59b6; color: white;"
        )
        self.btn_capture.clicked.connect(self._on_manual_capture)
        lay.addWidget(self.btn_capture)

        self.capture_count_label = QLabel("캡처: 0장")
        self.capture_count_label.setStyleSheet("font-weight: bold; font-size: 13px;")
        self.capture_count_label.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.capture_count_label)

        self.btn_clear_captures = QPushButton("캡처 초기화")
        self.btn_clear_captures.clicked.connect(self._on_clear_captures)
        lay.addWidget(self.btn_clear_captures)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_calib_group(self):
        g = QGroupBox("캘리브레이션 실행")
        lay = QVBoxLayout(g)

        min_row = QHBoxLayout()
        min_row.addWidget(QLabel("최소 캡처 수:"))
        self.min_cap_spin = QSpinBox()
        self.min_cap_spin.setRange(5, 100)
        self.min_cap_spin.setValue(15)
        min_row.addWidget(self.min_cap_spin)
        lay.addLayout(min_row)

        self.btn_calibrate = QPushButton("캘리브레이션 시작")
        self.btn_calibrate.setStyleSheet(
            "font-weight: bold; padding: 10px; background-color: #e67e22; color: white;"
        )
        self.btn_calibrate.clicked.connect(self._on_calibrate)
        lay.addWidget(self.btn_calibrate)

        self.undistort_check = QCheckBox("왜곡 보정 프리뷰")
        self.undistort_check.setEnabled(False)
        lay.addWidget(self.undistort_check)

        save_row = QHBoxLayout()
        self.btn_save_json = QPushButton("JSON 저장")
        self.btn_save_json.clicked.connect(self._on_save_json)
        self.btn_save_json.setEnabled(False)
        save_row.addWidget(self.btn_save_json)

        self.btn_save_npz = QPushButton("NPZ 저장")
        self.btn_save_npz.clicked.connect(self._on_save_npz)
        self.btn_save_npz.setEnabled(False)
        save_row.addWidget(self.btn_save_npz)
        lay.addLayout(save_row)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_board_gen_group(self):
        g = QGroupBox("보드 이미지 생성")
        lay = QVBoxLayout(g)

        sz_row = QHBoxLayout()
        sz_row.addWidget(QLabel("출력 크기(px):"))
        self.board_px_w = QSpinBox()
        self.board_px_w.setRange(200, 4000)
        self.board_px_w.setValue(1200)
        sz_row.addWidget(self.board_px_w)
        sz_row.addWidget(QLabel("×"))
        self.board_px_h = QSpinBox()
        self.board_px_h.setRange(200, 4000)
        self.board_px_h.setValue(900)
        sz_row.addWidget(self.board_px_h)
        lay.addLayout(sz_row)

        self.btn_gen_board = QPushButton("보드 이미지 생성 & 저장")
        self.btn_gen_board.clicked.connect(self._on_gen_board)
        lay.addWidget(self.btn_gen_board)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    # ── 탭 콘텐츠 ──────────────────────────────────────────

    def _build_preview_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)

        self.preview_label = QLabel("카메라를 시작하세요")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet("background: #1a1a1a; color: #aaa; font-size: 14px;")
        self.preview_label.setMinimumSize(640, 480)
        self.preview_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(self.preview_label)

        self.detect_status_label = QLabel("")
        self.detect_status_label.setAlignment(Qt.AlignCenter)
        self.detect_status_label.setStyleSheet("font-size: 13px; font-weight: bold; padding: 4px;")
        lay.addWidget(self.detect_status_label)

        return w

    def _build_result_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)

        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setFont(QFont("Monospace", 10))
        self.result_text.setPlaceholderText("캘리브레이션을 실행하면 결과가 표시됩니다.")
        lay.addWidget(self.result_text)

        self.undistort_preview_label = QLabel("")
        self.undistort_preview_label.setAlignment(Qt.AlignCenter)
        self.undistort_preview_label.setMaximumHeight(300)
        lay.addWidget(self.undistort_preview_label)

        return w

    # ── 카메라 제어 ─────────────────────────────────────────

    def _on_cam_start(self):
        cam_idx = int(self.cam_combo.currentText())
        res_text = self.res_combo.currentText()
        if "×" in res_text or "x" in res_text.lower():
            parts = res_text.lower().replace("×", "x").split("x")
            w, h = int(parts[0]), int(parts[1])
        else:
            w, h = 0, 0

        if self._cam_thread and self._cam_thread.isRunning():
            self._cam_thread.stop()
        if self._detect_thread and self._detect_thread.isRunning():
            self._detect_thread.stop()

        # 감지 스레드 시작
        self._detect_thread = DetectThread()
        self._detect_thread.result_ready.connect(self._on_detect_result)
        self._sync_detect_params()
        self._detect_thread.start()

        # 카메라 스레드 시작
        self._cam_thread = CameraThread(cam_idx, w, h)
        self._cam_thread.frame_ready.connect(self._on_frame)
        self._cam_thread.start()

        self.btn_cam_start.setEnabled(False)
        self.btn_cam_stop.setEnabled(True)
        self.cam_status.setText("● 실행 중")
        self.cam_status.setStyleSheet("color: #27ae60; font-weight: bold;")
        self.log(f"카메라 {cam_idx} 시작 ({w}×{h if w else '기본'})")

    def _on_cam_stop(self):
        if self._cam_thread:
            self._cam_thread.stop()
            self._cam_thread = None
        if self._detect_thread:
            self._detect_thread.stop()
            self._detect_thread = None
        self.btn_cam_start.setEnabled(True)
        self.btn_cam_stop.setEnabled(False)
        self.cam_status.setText("● 중지")
        self.cam_status.setStyleSheet("color: gray; font-weight: bold;")
        self.preview_label.setText("카메라를 시작하세요")
        self.preview_label.setPixmap(QPixmap())
        self.log("카메라 중지")

    def _sync_detect_params(self):
        """UI 설정을 감지 스레드에 반영"""
        dt = self._detect_thread
        if dt is None:
            return
        dt.pattern_idx = self.pattern_combo.currentIndex()
        dt.chess_cols = self.chess_cols.value()
        dt.chess_rows = self.chess_rows.value()
        dt.chess_sq_mm = self.chess_sq.value()
        dt.charuco_cols = self.charuco_cols.value()
        dt.charuco_rows = self.charuco_rows.value()
        dt.charuco_sq_mm = self.charuco_sq.value()
        dt.charuco_mk_mm = self.charuco_mk.value()
        dt.aruco_dict_id = ARUCO_DICTS[self.aruco_dict_combo.currentText()]
        dt.show_overlay = self.detect_check.isChecked()

    # ── 패턴 타입 전환 ──────────────────────────────────────

    def _on_pattern_changed(self, idx: int):
        self.chess_widget.setVisible(idx == 0)
        self.charuco_widget.setVisible(idx == 1)

    # ── 패턴 감지 (ChArUco 보드 생성 헬퍼) ───────────────────

    def _make_charuco_board(self):
        dict_name = self.aruco_dict_combo.currentText()
        aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICTS[dict_name])
        cols = self.charuco_cols.value()
        rows = self.charuco_rows.value()
        sq_m = self.charuco_sq.value() / 1000.0
        mk_m = self.charuco_mk.value() / 1000.0
        return cv2.aruco.CharucoBoard((cols, rows), sq_m, mk_m, aruco_dict), aruco_dict

    # ── 프레임 처리 (프리뷰만 — 감지 없이 빠르게) ──────────

    def _on_frame(self, frame: np.ndarray):
        with self._frame_lock:
            self._latest_frame = frame.copy()

        h, w = frame.shape[:2]
        self._img_size = (w, h)

        # 프리뷰용 이미지: 감지 결과 오버레이가 있으면 그것, 없으면 원본
        if self._det_overlay is not None and self._det_overlay.shape == frame.shape:
            draw = self._det_overlay.copy()
        else:
            draw = frame.copy()

        # 왜곡 보정 프리뷰
        if self.undistort_check.isChecked() and self._K is not None:
            draw = cv2.undistort(draw, self._K, self._D)

        # 상태 OSD
        n_cap = len(self._obj_points)
        n_min = self.min_cap_spin.value()
        border_color = "#27ae60" if n_cap >= n_min else "#e67e22"
        cv2.rectangle(draw, (0, 0), (w - 1, h - 1),
                      tuple(int(border_color.lstrip("#")[i:i+2], 16) for i in (4, 2, 0)), 4)
        cv2.putText(draw, f"Captured: {n_cap}/{n_min}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 200, 0) if n_cap >= n_min else (0, 140, 255), 2)

        # QPixmap 변환 및 표시
        pw = self.preview_label.width()
        ph = self.preview_label.height()
        self.preview_label.setPixmap(ndarray_to_qpixmap(draw, pw, ph))
        self.capture_count_label.setText(f"캡처: {n_cap}장")

        # 감지 스레드에 프레임 제출 (이미 처리 중이면 덮어씀 → 자연스러운 스로틀)
        if self._detect_thread:
            self._sync_detect_params()
            self._detect_thread.submit_frame(frame)

    # ── 감지 결과 콜백 (DetectThread → 메인 스레드) ──────────

    def _on_detect_result(self, found: bool, overlay, pts):
        """감지 스레드에서 결과가 올 때마다 호출"""
        self._det_found = found
        self._det_overlay = overlay
        self._det_pts = pts

        n_cap = len(self._obj_points)
        n_min = self.min_cap_spin.value()
        if found:
            self.detect_status_label.setText(f"✔ 패턴 감지됨 | 캡처: {n_cap}/{n_min}")
            self.detect_status_label.setStyleSheet(
                "color: #27ae60; font-size: 13px; font-weight: bold;")
            # 자동 캡처
            now = time.time()
            interval = self.auto_interval_spin.value()
            if (self.auto_cap_check.isChecked()
                    and now - self._last_capture_time >= interval
                    and pts is not None):
                self._capture_one(pts[0], pts[1])
        else:
            self.detect_status_label.setText(f"✘ 패턴 없음 | 캡처: {n_cap}/{n_min}")
            self.detect_status_label.setStyleSheet(
                "color: #e74c3c; font-size: 13px; font-weight: bold;")

    # ── 캡처 ────────────────────────────────────────────────

    def _capture_one(self, obj_pts: np.ndarray, img_pts: np.ndarray):
        self._obj_points.append(obj_pts.astype(np.float32))
        self._img_points.append(img_pts.astype(np.float32))
        self._last_capture_time = time.time()
        n = len(self._obj_points)
        self.log(f"캡처 #{n}")

    def _on_manual_capture(self):
        if not self._det_found or self._det_pts is None:
            self.log("패턴이 감지되지 않았습니다. 보드를 카메라에 보여주세요.")
            return
        obj_pts, img_pts = self._det_pts
        self._capture_one(obj_pts, img_pts)

    def _on_clear_captures(self):
        self._obj_points.clear()
        self._img_points.clear()
        self.capture_count_label.setText("캡처: 0장")
        self.log("캡처 데이터 초기화")

    # ── 캘리브레이션 ────────────────────────────────────────

    def _on_calibrate(self):
        n = len(self._obj_points)
        n_min = self.min_cap_spin.value()
        if n < n_min:
            QMessageBox.warning(self, "캡처 부족",
                                f"최소 {n_min}장 필요합니다. (현재 {n}장)")
            return
        if self._img_size is None:
            self.log("이미지 크기를 알 수 없습니다.")
            return

        self.log(f"캘리브레이션 시작 ({n}장)...")

        def _run():
            try:
                rms, K, D, rvecs, tvecs = cv2.calibrateCamera(
                    self._obj_points,
                    self._img_points,
                    self._img_size,
                    None, None
                )
                self._K = K
                self._D = D
                self._rms = rms
                self.log_signal.emit(f"완료! RMS 재투영 오차: {rms:.4f}px")
                self.calib_done_signal.emit(rms, K, D)
            except Exception as e:
                self.log_signal.emit(f"캘리브레이션 오류: {e}")

        threading.Thread(target=_run, daemon=True).start()

    def _show_results(self, rms: float, K: np.ndarray, D: np.ndarray):
        quality = "우수" if rms < 0.5 else ("양호" if rms < 1.0 else "불량 (재시도 권장)")
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        w, h = self._img_size

        text = f"""=== 카메라 캘리브레이션 결과 ===

RMS 재투영 오차: {rms:.6f} px  [{quality}]
이미지 해상도:   {w} × {h}

카메라 행렬 (K):
  fx = {fx:.4f}   fy = {fy:.4f}
  cx = {cx:.4f}   cy = {cy:.4f}

  [{fx:.4f},    0.0000, {cx:.4f}]
  [   0.0000, {fy:.4f}, {cy:.4f}]
  [   0.0000,    0.0000,    1.0000]

왜곡 계수 (D = [k1, k2, p1, p2, k3]):
  {D.flatten().tolist()}

NumPy 형식:
  K = {repr(K.tolist())}
  D = {repr(D.flatten().tolist())}
"""
        self.result_text.setPlainText(text)
        self.tabs.setCurrentIndex(1)

        # 버튼 활성화
        self.btn_save_json.setEnabled(True)
        self.btn_save_npz.setEnabled(True)
        self.undistort_check.setEnabled(True)

        # 왜곡 보정 프리뷰 업데이트
        with self._frame_lock:
            frame = self._latest_frame
        if frame is not None:
            undist = cv2.undistort(frame, K, D)
            combined = np.hstack([frame, undist])
            cv2.putText(combined, "원본", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(combined, "보정", (frame.shape[1] + 10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            px = ndarray_to_qpixmap(combined, 900, 280)
            self.undistort_preview_label.setPixmap(px)

    # ── 저장 ────────────────────────────────────────────────

    def _on_save_json(self):
        if self._K is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "JSON 저장", "camera_calib.json", "JSON (*.json)"
        )
        if not path:
            return
        data = {
            "image_size": list(self._img_size),
            "rms": float(self._rms),
            "camera_matrix": self._K.tolist(),
            "dist_coeffs": self._D.flatten().tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        self.log(f"JSON 저장: {path}")

    def _on_save_npz(self):
        if self._K is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "NPZ 저장", "camera_calib.npz", "NumPy NPZ (*.npz)"
        )
        if not path:
            return
        np.savez(path,
                 camera_matrix=self._K,
                 dist_coeffs=self._D,
                 image_size=np.array(self._img_size),
                 rms=np.array(self._rms))
        self.log(f"NPZ 저장: {path}")

    # ── 보드 이미지 생성 ─────────────────────────────────────

    def _on_gen_board(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "보드 이미지 저장", "calib_board.png", "PNG (*.png)"
        )
        if not path:
            return

        out_w = self.board_px_w.value()
        out_h = self.board_px_h.value()

        try:
            if self.pattern_combo.currentIndex() == 0:
                # 체스보드
                cols = self.chess_cols.value()   # 이미 칸 수
                rows = self.chess_rows.value()
                sq = min(out_w // cols, out_h // rows)
                img_w = sq * cols
                img_h = sq * rows
                board_img = np.ones((img_h, img_w), dtype=np.uint8) * 255
                for r in range(rows):
                    for c in range(cols):
                        if (r + c) % 2 == 1:
                            board_img[r*sq:(r+1)*sq, c*sq:(c+1)*sq] = 0
                # 여백 추가
                pad = 20
                final = np.ones((img_h + pad*2, img_w + pad*2), dtype=np.uint8) * 255
                final[pad:pad+img_h, pad:pad+img_w] = board_img
                cv2.imwrite(path, final)
                self.log(f"체스보드 이미지 저장: {path} ({cols}×{rows}, 칸={sq}px)")
            else:
                # ChArUco
                board, _ = self._make_charuco_board()
                board_img = board.generateImage((out_w, out_h), marginSize=20, borderBits=1)
                cv2.imwrite(path, board_img)
                self.log(f"ChArUco 보드 이미지 저장: {path}")

            # 미리보기
            img = cv2.imread(path)
            if img is not None:
                px = ndarray_to_qpixmap(img, 900, 280)
                self.undistort_preview_label.setPixmap(px)
                self.tabs.setCurrentIndex(1)
        except Exception as e:
            QMessageBox.critical(self, "오류", f"보드 이미지 생성 실패:\n{e}")

    # ── 로그 ────────────────────────────────────────────────

    def log(self, msg: str):
        self.log_signal.emit(msg)

    def _append_log(self, msg: str):
        from datetime import datetime
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{ts}] {msg}")
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )

    # ── 종료 ────────────────────────────────────────────────

    def closeEvent(self, event):
        if self._detect_thread:
            self._detect_thread.stop()
        if self._cam_thread:
            self._cam_thread.stop()
        event.accept()


# ── 진입점 ────────────────────────────────────────────────

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = CameraCalibUI()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
