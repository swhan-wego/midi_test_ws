#!/usr/bin/env python3
"""AprilTag 비주얼 서보잉 — 화면 중앙 유지 + 일정 거리 추종

카메라에 비친 AprilTag가 화면 가운데에 오도록,
적당한 거리를 유지하며 로봇팔이 따라갑니다.

TF 불필요 — 카메라 프레임 오차를 직접 로봇 이동량으로 변환.

실행:
  python3 apriltag_follow_ui.py
"""

import os
import sys
import math
import time
import json
import threading
from typing import Optional, List
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
import cv2

os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QLabel, QSpinBox, QDoubleSpinBox,
    QPushButton, QTextEdit, QComboBox, QSplitter,
    QCheckBox, QSizePolicy, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QPoint, QSettings
from PyQt5.QtGui import QFont, QImage, QPixmap, QPainter, QPen, QColor

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import String
from sensor_msgs.msg import Image

from piper_sdk import C_PiperInterface

# ── 단위 변환 ────────────────────────────────────────────

def rad_to_joint_unit(rad):
    return round(rad * 57295.7795)

# ── 행렬 유틸 ────────────────────────────────────────────

def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1]])

def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]])

def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])

def _trans(x, y, z):
    T = np.eye(4); T[0,3], T[1,3], T[2,3] = x, y, z; return T

def _rpy_matrix(r, p, y):
    return _rot_z(y) @ _rot_y(p) @ _rot_x(r)

# ── Midi 기구학 ──────────────────────────────────────────

class MidiKinematics:
    JOINTS = [
        ((0, 0, 0.05), (0, 0, 0), -1),
        ((0, 0, 0.0235), (-1.5708, 0, 0), +1),
        ((-0.093969, -0.034202, 0), (0, 0, 0), +1),
        ((0.048137, -0.067619, -0.0055), (1.5708, 0, 0.61087), +1),
        ((-0.00046798, 0, 0.042485), (-1.5708, -0.61087, 0), +1),
        ((0.059991, 0.042458, 1.7436e-05), (1.5708, -0.012784, 2.1817), +1),
    ]
    TCP_OFFSET = (0, 0, 0.11)
    JOINT_LIMITS = [
        (-2.36, 2.36), (0.0, 2.62), (-3.67, 0.0),
        (-1.57, 1.57), (-3.14, 0.0), (-1.57, 1.57),
    ]
    MAX_REACH_M = 0.28

    @classmethod
    def _fk_raw(cls, q):
        T = np.eye(4)
        for i, ((ox, oy, oz), (r, p, y), axis_sign) in enumerate(cls.JOINTS):
            T = T @ _trans(ox, oy, oz) @ _rpy_matrix(r, p, y) @ _rot_z(axis_sign * q[i])
        tx, ty, tz = cls.TCP_OFFSET
        T = T @ _trans(tx, ty, tz)
        return T[:3, 3]

    @classmethod
    def fk(cls, q):
        """사용자 좌표: 전방=X, 좌=Y, 위=Z"""
        raw = cls._fk_raw(q)
        return np.array([raw[1], raw[0], raw[2]])

    @classmethod
    def ik(cls, target_xyz_m, q_init=None):
        target = np.array(target_xyz_m, dtype=float)
        dist = np.linalg.norm(target)
        if dist > cls.MAX_REACH_M:
            return False, np.zeros(6), dist * 1000
        bounds = cls.JOINT_LIMITS
        q_ref = np.array(q_init) if q_init is not None else np.zeros(6)

        def cost(q):
            return np.sum((cls.fk(q) - target)**2) + 1e-6 * np.sum((q - q_ref)**2)

        guesses = [
            q_ref.copy(), np.zeros(6),
            np.array([0.0, 1.0, -1.5, 0.0, -1.5, 0.0]),
            np.array([0.0, 0.5, -0.8, 0.0, -0.8, 0.0]),
            np.array([0.0, 1.5, -2.0, 0.0, -2.0, 0.0]),
        ]
        rng = np.random.RandomState(42)
        for _ in range(5):
            q0 = q_ref + rng.uniform(-0.3, 0.3, 6)
            q0 = np.clip(q0, [lo for lo, hi in bounds], [hi for lo, hi in bounds])
            guesses.append(q0)

        best_q, best_err = None, float('inf')
        for q0 in guesses:
            res = minimize(cost, q0, method='SLSQP', bounds=bounds,
                           options={'maxiter': 500, 'ftol': 1e-15})
            err = np.linalg.norm(cls.fk(res.x) - target)
            if err < best_err:
                best_err, best_q = err, res.x.copy()
            if best_err < 0.001:
                break
        return best_err < 0.002, best_q, best_err * 1000

# ── 태그 파싱 ────────────────────────────────────────────

@dataclass
class TagInfo:
    tag_id: int
    x: float; y: float; z: float
    qx: float; qy: float; qz: float; qw: float

def parse_tag_info(csv_str: str) -> List[TagInfo]:
    tags = []
    for line in csv_str.strip().split('\n'):
        parts = line.split(',')
        if len(parts) >= 8:
            try:
                tags.append(TagInfo(
                    tag_id=int(parts[0]),
                    x=float(parts[1]), y=float(parts[2]), z=float(parts[3]),
                    qx=float(parts[4]), qy=float(parts[5]),
                    qz=float(parts[6]), qw=float(parts[7]),
                ))
            except ValueError:
                pass
    return tags

# ── ROS2 노드 ────────────────────────────────────────────

class TagSubNode(Node):
    def __init__(self):
        super().__init__('apriltag_follow')
        self.tags: List[TagInfo] = []
        self.tag_image: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self.create_subscription(String, '/apriltag/tag_info', self._tag_cb, 10)
        self.create_subscription(Image, '/apriltag/image', self._img_cb, 10)
        self.get_logger().info("AprilTag 토픽 구독 시작")

    def _tag_cb(self, msg):
        with self._lock:
            self.tags = parse_tag_info(msg.data)

    def _img_cb(self, msg):
        try:
            if msg.encoding in ('bgr8', 'rgb8'):
                img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                    msg.height, msg.width, 3)
                if msg.encoding == 'rgb8':
                    img = img[:, :, ::-1].copy()
            elif msg.encoding == 'mono8':
                g = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                    msg.height, msg.width)
                img = np.stack([g]*3, axis=-1)
            else:
                return
            with self._lock:
                self.tag_image = img
        except Exception:
            pass

    def get_tags(self):
        with self._lock:
            return list(self.tags)

    def get_image(self):
        with self._lock:
            return self.tag_image.copy() if self.tag_image is not None else None

# ── 클릭 가능한 프리뷰 위젯 ──────────────────────────────

class ClickablePreview(QLabel):
    """마우스 클릭으로 조준점을 설정할 수 있는 프리뷰 라벨.

    aim_norm: (nx, ny) — 이미지 정규화 좌표 (0~1). 기본 중앙(0.5, 0.5).
    """
    aim_changed = pyqtSignal(float, float)  # nx, ny

    def __init__(self, parent=None):
        super().__init__(parent)
        self.aim_norm = (0.5, 0.5)
        self._img_rect = None  # (x_offset, y_offset, disp_w, disp_h)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._img_rect:
            ox, oy, dw, dh = self._img_rect
            ix = event.x() - ox
            iy = event.y() - oy
            if 0 <= ix < dw and 0 <= iy < dh:
                nx = ix / dw
                ny = iy / dh
                self.aim_norm = (nx, ny)
                self.aim_changed.emit(nx, ny)
                self.update()
        elif event.button() == Qt.RightButton:
            # 우클릭 → 중앙으로 리셋
            self.aim_norm = (0.5, 0.5)
            self.aim_changed.emit(0.5, 0.5)
            self.update()
        super().mousePressEvent(event)

    def set_image(self, img_bgr, max_w=None, max_h=None):
        """BGR 이미지를 표시하고 조준점 오버레이를 그린다."""
        if max_w is None: max_w = self.width()
        if max_h is None: max_h = self.height()
        h, w = img_bgr.shape[:2]
        scale = min(max_w / w, max_h / h, 1.0)
        dw, dh = int(w * scale), int(h * scale)
        if scale < 1.0:
            img_bgr = cv2.resize(img_bgr, (dw, dh))
        else:
            dw, dh = w, h

        # 조준점 그리기
        ax = int(self.aim_norm[0] * dw)
        ay = int(self.aim_norm[1] * dh)
        cross_size = 15
        cv2.line(img_bgr, (ax - cross_size, ay), (ax + cross_size, ay), (0, 255, 0), 2)
        cv2.line(img_bgr, (ax, ay - cross_size), (ax, ay + cross_size), (0, 255, 0), 2)
        cv2.circle(img_bgr, (ax, ay), 6, (0, 255, 0), 1)

        rgb = img_bgr[:, :, ::-1].copy()
        qi = QImage(rgb.data, dw, dh, 3 * dw, QImage.Format_RGB888)
        pm = QPixmap.fromImage(qi)
        self.setPixmap(pm)

        # 이미지가 라벨 내에서 표시되는 위치 계산
        lw, lh = self.width(), self.height()
        ox = (lw - dw) // 2
        oy = (lh - dh) // 2
        self._img_rect = (ox, oy, dw, dh)


# ── 메인 UI ──────────────────────────────────────────────

class FollowUI(QMainWindow):
    log_signal = pyqtSignal(str)
    tags_signal = pyqtSignal(list)
    image_signal = pyqtSignal(object)
    task_done_signal = pyqtSignal()

    def __init__(self, ros_node: TagSubNode):
        super().__init__()
        self.setWindowTitle("AprilTag 추종")
        self.setMinimumSize(1100, 700)
        self.resize(1300, 800)

        self.ros_node = ros_node
        self.piper: Optional[C_PiperInterface] = None
        self.connected = False
        self._following = False
        self._worker: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._last_ik_q = None
        self._joint_offsets_deg = [0.0] * 6
        self._aim_norm = (0.5, 0.5)  # 조준점 (정규화 좌표)
        self._img_size = (640, 480)   # 원본 이미지 크기
        self._cam_matrix = None       # 카메라 내부 파라미터

        self.log_signal.connect(self._append_log)
        self.tags_signal.connect(self._update_tags)
        self.image_signal.connect(self._update_preview)
        self.task_done_signal.connect(self._on_task_done)

        self._init_ui()
        self._load_joint_cal()
        self._load_camera_calib()
        self._restore_settings()
        self._start_poll()

    # ── UI ─────────────────────────────────────────────────

    def _init_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6,6,6,6); root.setSpacing(4)

        self.status_label = QLabel("● 미연결")
        self.status_label.setStyleSheet(
            "color: gray; font-weight: bold; font-size: 13px; padding: 2px;")
        root.addWidget(self.status_label)

        hsplit = QSplitter(Qt.Horizontal); root.addWidget(hsplit)

        # ── 왼쪽 패널 ──
        left = QWidget(); left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0,0,0,0); left_lay.setSpacing(6)

        # 로봇 연결
        rg = QGroupBox("로봇"); rgl = QGridLayout(rg)
        rgl.addWidget(QLabel("CAN:"), 0, 0)
        self.can_combo = QComboBox(); self.can_combo.setEditable(True)
        self.can_combo.addItems(["can0","can1"]); rgl.addWidget(self.can_combo, 0, 1)
        self.btn_connect = QPushButton("연결 + Enable")
        self.btn_connect.setStyleSheet(
            "font-weight:bold; padding:8px; background:#2ecc71; color:white;")
        self.btn_connect.clicked.connect(self._on_connect)
        rgl.addWidget(self.btn_connect, 1, 0)
        self.btn_disconnect = QPushButton("연결 해제")
        self.btn_disconnect.clicked.connect(self._on_disconnect)
        self.btn_disconnect.setEnabled(False)
        rgl.addWidget(self.btn_disconnect, 1, 1)
        self.tcp_label = QLabel("TCP: ---")
        self.tcp_label.setStyleSheet("font-family:monospace; font-size:11px;")
        rgl.addWidget(self.tcp_label, 2, 0, 1, 2)
        left_lay.addWidget(rg)

        # 추종 설정
        sg = QGroupBox("추종 설정"); sgl = QGridLayout(sg)
        row = 0
        sgl.addWidget(QLabel("타겟 태그 ID:"), row, 0)
        self.tag_id_spin = QSpinBox(); self.tag_id_spin.setRange(0,999)
        self.tag_id_spin.setValue(0); sgl.addWidget(self.tag_id_spin, row, 1); row += 1

        sgl.addWidget(QLabel("유지 거리 (mm):"), row, 0)
        self.target_dist_spin = QDoubleSpinBox()
        self.target_dist_spin.setRange(30, 500); self.target_dist_spin.setValue(150)
        self.target_dist_spin.setDecimals(0)
        sgl.addWidget(self.target_dist_spin, row, 1); row += 1

        sgl.addWidget(QLabel("게인 (0~1):"), row, 0)
        self.gain_spin = QDoubleSpinBox()
        self.gain_spin.setRange(0.01, 1.0); self.gain_spin.setValue(0.3)
        self.gain_spin.setDecimals(2); self.gain_spin.setSingleStep(0.05)
        sgl.addWidget(self.gain_spin, row, 1); row += 1

        sgl.addWidget(QLabel("데드존 (mm):"), row, 0)
        self.deadzone_spin = QDoubleSpinBox()
        self.deadzone_spin.setRange(0, 50); self.deadzone_spin.setValue(5)
        self.deadzone_spin.setDecimals(0)
        sgl.addWidget(self.deadzone_spin, row, 1); row += 1

        sgl.addWidget(QLabel("최대 스텝 (mm):"), row, 0)
        self.max_step_spin = QDoubleSpinBox()
        self.max_step_spin.setRange(1, 50); self.max_step_spin.setValue(15)
        self.max_step_spin.setDecimals(0)
        sgl.addWidget(self.max_step_spin, row, 1); row += 1

        sgl.addWidget(QLabel("속도 (%):"), row, 0)
        self.speed_spin = QSpinBox()
        self.speed_spin.setRange(5, 100); self.speed_spin.setValue(30)
        sgl.addWidget(self.speed_spin, row, 1); row += 1

        # 축 매핑
        sep = QLabel("── 카메라→로봇 축 매핑 ──")
        sep.setStyleSheet("color:#888; font-size:10px;")
        sgl.addWidget(sep, row, 0, 1, 2); row += 1

        axes = ["+X","-X","+Y","-Y","+Z","-Z"]
        sgl.addWidget(QLabel("cam X(좌우)→로봇:"), row, 0)
        self.map_x = QComboBox(); self.map_x.addItems(axes)
        self.map_x.setCurrentText("-Y")
        sgl.addWidget(self.map_x, row, 1); row += 1

        sgl.addWidget(QLabel("cam Y(상하)→로봇:"), row, 0)
        self.map_y = QComboBox(); self.map_y.addItems(axes)
        self.map_y.setCurrentText("-Z")
        sgl.addWidget(self.map_y, row, 1); row += 1

        sgl.addWidget(QLabel("cam Z(거리)→로봇:"), row, 0)
        self.map_z = QComboBox(); self.map_z.addItems(axes)
        self.map_z.setCurrentText("+X")
        sgl.addWidget(self.map_z, row, 1); row += 1

        left_lay.addWidget(sg)

        # 버튼
        bg = QGroupBox("제어"); bgl = QVBoxLayout(bg)
        self.btn_follow = QPushButton("추종 시작")
        self.btn_follow.setStyleSheet(
            "font-weight:bold; padding:10px; background:#3498db; color:white;")
        self.btn_follow.clicked.connect(self._on_follow)
        self.btn_follow.setEnabled(False); bgl.addWidget(self.btn_follow)
        self.btn_stop = QPushButton("정지")
        self.btn_stop.setStyleSheet(
            "font-weight:bold; padding:10px; background:#e74c3c; color:white;")
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_stop.setEnabled(False); bgl.addWidget(self.btn_stop)
        self.btn_home = QPushButton("홈 위치")
        self.btn_home.clicked.connect(self._on_home)
        self.btn_home.setEnabled(False); bgl.addWidget(self.btn_home)
        self.follow_status = QLabel("")
        self.follow_status.setAlignment(Qt.AlignCenter)
        self.follow_status.setWordWrap(True)
        self.follow_status.setStyleSheet("font-weight:bold; font-size:12px;")
        bgl.addWidget(self.follow_status)
        left_lay.addWidget(bg)

        # 그리퍼
        gg = QGroupBox("그리퍼"); ggl = QGridLayout(gg)
        ggl.addWidget(QLabel("토크:"), 0, 0)
        self.gripper_effort_spin = QSpinBox()
        self.gripper_effort_spin.setRange(0, 1500)
        self.gripper_effort_spin.setValue(800)
        ggl.addWidget(self.gripper_effort_spin, 0, 1)
        self.btn_grip_open = QPushButton("열기")
        self.btn_grip_open.setStyleSheet(
            "font-weight:bold; padding:8px; background:#27ae60; color:white;")
        self.btn_grip_open.clicked.connect(self._on_gripper_open)
        self.btn_grip_open.setEnabled(False)
        ggl.addWidget(self.btn_grip_open, 1, 0)
        self.btn_grip_close = QPushButton("닫기")
        self.btn_grip_close.setStyleSheet(
            "font-weight:bold; padding:8px; background:#8e44ad; color:white;")
        self.btn_grip_close.clicked.connect(self._on_gripper_close)
        self.btn_grip_close.setEnabled(False)
        ggl.addWidget(self.btn_grip_close, 1, 1)
        left_lay.addWidget(gg)

        left_lay.addStretch()
        left.setMinimumWidth(280); left.setMaximumWidth(360)
        hsplit.addWidget(left)

        # ── 오른쪽 패널 ──
        right = QWidget(); right_lay = QVBoxLayout(right)
        right_lay.setContentsMargins(0,0,0,0); right_lay.setSpacing(4)

        self.preview = ClickablePreview("좌클릭: 조준점 설정 | 우클릭: 중앙 리셋")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet("background:#1a1a1a; color:#aaa; font-size:13px;")
        self.preview.setMinimumSize(640,400)
        self.preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.preview.setCursor(Qt.CrossCursor)
        self.preview.aim_changed.connect(self._on_aim_changed)
        right_lay.addWidget(self.preview)

        # 조준점 표시
        aim_row = QHBoxLayout()
        aim_row.addWidget(QLabel("조준점:"))
        self.aim_label = QLabel("중앙 (0.50, 0.50)")
        self.aim_label.setStyleSheet("font-family:monospace; font-size:11px; color:#2ecc71;")
        aim_row.addWidget(self.aim_label)
        self.btn_aim_reset = QPushButton("리셋")
        self.btn_aim_reset.setMaximumWidth(60)
        self.btn_aim_reset.clicked.connect(self._reset_aim)
        aim_row.addStretch()
        right_lay.addLayout(aim_row)

        tg = QGroupBox("감지된 태그"); tgl = QVBoxLayout(tg)
        self.tag_table = QTableWidget(0, 5)
        self.tag_table.setHorizontalHeaderLabels(
            ["ID","X(mm)","Y(mm)","Z(mm)","거리(mm)"])
        self.tag_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tag_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tag_table.setMaximumHeight(130)
        tgl.addWidget(self.tag_table); right_lay.addWidget(tg)

        lg = QGroupBox("로그"); lgl = QVBoxLayout(lg)
        self.log_text = QTextEdit(); self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(120)
        self.log_text.setFont(QFont("Monospace", 9))
        lgl.addWidget(self.log_text); right_lay.addWidget(lg)

        hsplit.addWidget(right)
        hsplit.setStretchFactor(0, 0); hsplit.setStretchFactor(1, 1)

    # ── ROS 폴링 ──────────────────────────────────────────

    def _start_poll(self):
        self._timer = QTimer(); self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll); self._timer.start()

    def _poll(self):
        tags = self.ros_node.get_tags()
        if tags:
            self.tags_signal.emit(tags)
        img = self.ros_node.get_image()
        if img is not None:
            self.image_signal.emit(img)
        if self.connected and self.piper:
            try:
                q = self._read_cal_joints_rad()
                tcp = MidiKinematics.fk(q) * 1000
                self.tcp_label.setText(
                    f"TCP: X={tcp[0]:.1f} Y={tcp[1]:.1f} Z={tcp[2]:.1f} mm")
            except Exception:
                pass
        n = len(tags); ids = [t.tag_id for t in tags]
        conn = "연결됨" if self.connected else "미연결"
        mode = " | 추종 중" if self._following else ""
        self.status_label.setText(f"● {conn}{mode} | 태그 {n}개: {ids}")
        c = "#27ae60" if self.connected and n > 0 else "gray"
        self.status_label.setStyleSheet(
            f"color:{c}; font-weight:bold; font-size:13px; padding:2px;")

    def _update_tags(self, tags):
        self.tag_table.setRowCount(len(tags))
        for row, t in enumerate(tags):
            xm, ym, zm = t.x*1000, t.y*1000, t.z*1000
            d = math.sqrt(xm**2 + ym**2 + zm**2)
            for col, v in enumerate([
                str(t.tag_id), f"{xm:.1f}", f"{ym:.1f}", f"{zm:.1f}", f"{d:.1f}"
            ]):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignCenter)
                self.tag_table.setItem(row, col, item)

    def _update_preview(self, img):
        if img is None:
            return
        self._img_size = (img.shape[1], img.shape[0])
        self.preview.set_image(img.copy())

    # ── 관절 캘리브레이션 ─────────────────────────────────

    def _load_joint_cal(self):
        path = os.path.join(os.path.dirname(__file__), "joint_cal.json")
        try:
            with open(path) as f:
                data = json.load(f)
            self._joint_offsets_deg = data.get("joint_offsets_deg", [0.0]*6)
            self.log(f"관절 오프셋: {self._joint_offsets_deg}")
        except Exception:
            self.log("joint_cal.json 없음, 오프셋 0")

    def _read_raw_joints_deg(self):
        js = self.piper.GetArmJointMsgs().joint_state
        raw = [js.joint_1, js.joint_2, js.joint_3,
               js.joint_4, js.joint_5, js.joint_6]
        return [j / 1000.0 for j in raw]

    def _read_cal_joints_rad(self):
        raw = self._read_raw_joints_deg()
        return [math.radians(raw[i] + self._joint_offsets_deg[i]) for i in range(6)]

    def _offsets_rad(self):
        return [math.radians(d) for d in self._joint_offsets_deg]

    # ── 카메라 캘리브레이션 ───────────────────────────────

    def _load_camera_calib(self):
        path = os.path.join(os.path.dirname(__file__), "camera_calib.json")
        try:
            with open(path) as f:
                data = json.load(f)
            K = np.array(data["camera_matrix"])
            self._cam_matrix = K
            self._img_size = tuple(data.get("image_size", [640, 480]))
            self.log(f"카메라 캘리브 로드: fx={K[0,0]:.0f} fy={K[1,1]:.0f} "
                     f"cx={K[0,2]:.0f} cy={K[1,2]:.0f}")
        except Exception:
            self.log("camera_calib.json 없음, 기본 중앙점 사용")

    # ── 조준점 ────────────────────────────────────────────

    def _on_aim_changed(self, nx, ny):
        self._aim_norm = (nx, ny)
        self.aim_label.setText(f"({nx:.2f}, {ny:.2f})")
        self.aim_label.setStyleSheet(
            "font-family:monospace; font-size:11px; color:#e67e22;")
        self.log(f"조준점 설정: ({nx:.2f}, {ny:.2f})")

    def _reset_aim(self):
        self._aim_norm = (0.5, 0.5)
        self.preview.aim_norm = (0.5, 0.5)
        self.aim_label.setText("중앙 (0.50, 0.50)")
        self.aim_label.setStyleSheet(
            "font-family:monospace; font-size:11px; color:#2ecc71;")
        self.log("조준점 리셋 → 중앙")

    def _aim_offset_cam(self, tag_z_m):
        """조준점이 중앙이 아닐 때, 카메라 프레임에서의 XY 오프셋(m) 반환.

        태그의 깊이(Z)와 카메라 내부 파라미터를 이용해
        조준점 픽셀 → 카메라 3D 오프셋으로 변환.

        Returns: (offset_x_m, offset_y_m) — 태그 x,y에서 빼면 조준점 기준 오차
        """
        nx, ny = self._aim_norm
        w, h = self._img_size

        # 조준점의 픽셀 좌표
        px = nx * w
        py = ny * h

        if self._cam_matrix is not None:
            fx = self._cam_matrix[0, 0]
            fy = self._cam_matrix[1, 1]
            cx = self._cam_matrix[0, 2]
            cy = self._cam_matrix[1, 2]
        else:
            # 캘리브 없으면 대략적 추정
            fx = fy = w * 0.75
            cx, cy = w / 2, h / 2

        # 조준점 → 정규화 카메라 좌표 × 깊이 = 3D 오프셋
        offset_x = (px - cx) / fx * tag_z_m
        offset_y = (py - cy) / fy * tag_z_m
        return offset_x, offset_y

    # ── 축 매핑 ───────────────────────────────────────────

    def _map_cam_to_robot(self, cx, cy, cz):
        """카메라 오차 (cx, cy, cz) → 로봇 사용자 좌표 이동량 (dx, dy, dz) mm

        cam X = 우(+), Y = 하(+), Z = 전방(+)
        robot X = 전방, Y = 좌, Z = 위
        """
        robot = [0.0, 0.0, 0.0]  # x, y, z
        idx = {'X': 0, 'Y': 1, 'Z': 2}

        for cam_val, combo in [(cx, self.map_x), (cy, self.map_y), (cz, self.map_z)]:
            txt = combo.currentText()
            sign = 1 if txt.startswith('+') else -1
            robot[idx[txt[-1]]] += sign * cam_val

        return robot[0], robot[1], robot[2]

    # ── 로봇 연결 ─────────────────────────────────────────

    def _on_connect(self):
        can = self.can_combo.currentText().strip() or "can0"
        self.log(f"연결: {can}")
        self.btn_connect.setEnabled(False)

        def work():
            try:
                piper = C_PiperInterface(can_name=can)
                piper.ConnectPort()
                start = time.time()
                while time.time() - start < 10:
                    ok = all(getattr(
                        piper.GetArmLowSpdInfoMsgs(), f'motor_{i+1}'
                    ).foc_status.driver_enable_status for i in range(6))
                    piper.EnableArm(7)
                    if ok:
                        break
                    time.sleep(0.5)
                else:
                    self.log_signal.emit("Enable 시간 초과")
                    self.task_done_signal.emit(); return
                self.piper = piper; self.connected = True
                self.log_signal.emit(f"연결 완료: {can}, 초기 위치 이동...")
                # 홈 이동
                j = [0]*6; deadline = time.time() + 10; settle = 0
                while time.time() < deadline:
                    piper.MotionCtrl_2(0x01, 0x01, 30, 0x00)
                    piper.JointCtrl(*j)
                    try:
                        js = piper.GetArmJointMsgs().joint_state
                        cur = [js.joint_1, js.joint_2, js.joint_3,
                               js.joint_4, js.joint_5, js.joint_6]
                        if max(abs(c) for c in cur) < 500:
                            settle += 1
                            if settle >= 15: break
                        else: settle = 0
                    except Exception: pass
                    time.sleep(0.01)
                self.log_signal.emit("초기 위치 완료")
                self.task_done_signal.emit()
            except Exception as e:
                self.log_signal.emit(f"연결 오류: {e}")
                self.task_done_signal.emit()

        self._worker = threading.Thread(target=work, daemon=True)
        self._worker.start()

    def _on_disconnect(self):
        self._on_stop()
        if self.piper:
            try: self.piper.DisableArm(7)
            except Exception: pass
            self.piper = None
        self.connected = False
        self.log("연결 해제"); self._on_task_done()

    def _on_task_done(self):
        self.btn_connect.setEnabled(not self.connected)
        self.btn_disconnect.setEnabled(self.connected)
        self.btn_follow.setEnabled(self.connected and not self._following)
        self.btn_stop.setEnabled(self._following)
        self.btn_home.setEnabled(self.connected and not self._following)
        self.btn_grip_open.setEnabled(self.connected)
        self.btn_grip_close.setEnabled(self.connected)

    # ── IK 계산 (논블로킹) ─────────────────────────────────

    def _ik_solve(self, x_mm, y_mm, z_mm):
        """IK만 풀고 관절 단위값 리스트 반환. 실패 시 None."""
        target_m = [x_mm/1000.0, y_mm/1000.0, z_mm/1000.0]
        try:
            q_cur = np.array(self._read_cal_joints_rad())
        except Exception:
            q_cur = self._last_ik_q

        ok, q, err = MidiKinematics.ik(target_m, q_cur)
        if not ok:
            return None
        self._last_ik_q = q
        offsets = self._offsets_rad()
        return [rad_to_joint_unit(q[i] - offsets[i]) for i in range(6)]

    def _send_joints(self, j, speed):
        """관절 명령 1회 전송 (논블로킹)."""
        self.piper.MotionCtrl_2(0x01, 0x01, speed, 0x00)
        self.piper.JointCtrl(*j)

    def _move_to_blocking(self, x_mm, y_mm, z_mm, speed, timeout=8.0):
        """홈 이동 등 도착까지 대기가 필요한 경우용."""
        j = self._ik_solve(x_mm, y_mm, z_mm)
        if j is None:
            return False
        deadline = time.time() + timeout; settle = 0
        while time.time() < deadline:
            if self._stop_event.is_set():
                return False
            self._send_joints(j, speed)
            try:
                js = self.piper.GetArmJointMsgs().joint_state
                cur = [js.joint_1, js.joint_2, js.joint_3,
                       js.joint_4, js.joint_5, js.joint_6]
                if max(abs(cur[i] - j[i]) for i in range(6)) < 500:
                    settle += 1
                    if settle >= 15: return True
                else: settle = 0
            except Exception: pass
            time.sleep(0.01)
        return True

    # ── 추종 루프 ─────────────────────────────────────────

    def _on_follow(self):
        if not self.connected:
            return
        self._following = True
        self._stop_event.clear()
        self._on_task_done()
        self.follow_status.setText("추종 중...")
        self.follow_status.setStyleSheet("color:#3498db; font-weight:bold;")

        target_id = self.tag_id_spin.value()

        def loop():
            try:
                cur_j = None       # 현재 전송 중인 관절 명령
                log_tick = 0       # 로그 주기 제어

                while not self._stop_event.is_set():
                    # 파라미터 (매 루프마다 UI에서 읽기)
                    target_dist = self.target_dist_spin.value()
                    gain = self.gain_spin.value()
                    deadzone = self.deadzone_spin.value()
                    max_step = self.max_step_spin.value()
                    speed = self.speed_spin.value()

                    # 현재 명령이 있으면 계속 전송 (끊김 방지)
                    if cur_j is not None:
                        self._send_joints(cur_j, speed)

                    # 태그 찾기
                    tags = self.ros_node.get_tags()
                    tag = None
                    for t in tags:
                        if t.tag_id == target_id:
                            tag = t; break
                    if tag is None:
                        time.sleep(0.02); continue

                    # 조준점 오프셋 적용 (카메라 3D 좌표 보정)
                    aim_ox, aim_oy = self._aim_offset_cam(tag.z)

                    # 카메라 프레임 오차 (mm)
                    # 태그 위치 - 조준점 = 조준점 기준 오차
                    err_cx = (tag.x - aim_ox) * 1000
                    err_cy = (tag.y - aim_oy) * 1000
                    err_cz = (tag.z * 1000) - target_dist

                    err_total = math.sqrt(err_cx**2 + err_cy**2 + err_cz**2)
                    if err_total < deadzone:
                        time.sleep(0.02); continue

                    # 카메라 오차 → 로봇 이동량 (축 매핑)
                    dx, dy, dz = self._map_cam_to_robot(err_cx, err_cy, err_cz)

                    # 게인 + 최대 스텝 제한
                    dx *= gain; dy *= gain; dz *= gain
                    step = math.sqrt(dx**2 + dy**2 + dz**2)
                    if step > max_step:
                        s = max_step / step
                        dx *= s; dy *= s; dz *= s

                    # 현재 TCP
                    try:
                        q_rad = self._read_cal_joints_rad()
                        tcp = MidiKinematics.fk(q_rad) * 1000
                    except Exception:
                        time.sleep(0.02); continue

                    # 목표 TCP
                    gx = tcp[0] + dx
                    gy = tcp[1] + dy
                    gz = tcp[2] + dz

                    # IK 풀기 (논블로킹)
                    j = self._ik_solve(gx, gy, gz)
                    if j is not None:
                        cur_j = j
                        self._send_joints(cur_j, speed)

                    # 로그 (0.5초마다)
                    log_tick += 1
                    if log_tick >= 25:
                        log_tick = 0
                        self.log_signal.emit(
                            f"tag{target_id}: err=({err_cx:.0f},{err_cy:.0f},{err_cz:.0f}) "
                            f"→ ({gx:.0f},{gy:.0f},{gz:.0f})")
                    self.follow_status.setText(
                        f"태그{target_id} 추종\n"
                        f"오차: {err_total:.0f}mm\n"
                        f"목표: ({gx:.0f}, {gy:.0f}, {gz:.0f})")

                    time.sleep(0.02)  # ~50Hz 루프

            except Exception as e:
                self.log_signal.emit(f"추종 오류: {e}")
            finally:
                self._following = False
                self.task_done_signal.emit()

        self._worker = threading.Thread(target=loop, daemon=True)
        self._worker.start()

    def _on_stop(self):
        self._stop_event.set()
        self._following = False
        self.follow_status.setText("정지")
        self.follow_status.setStyleSheet("color:gray; font-weight:bold;")
        self._on_task_done()

    def _on_home(self):
        if not self.connected:
            return
        self._following = True
        self._stop_event.clear()
        self._on_task_done()

        def work():
            try:
                j = [0]*6; deadline = time.time() + 10; settle = 0
                while time.time() < deadline and not self._stop_event.is_set():
                    self.piper.MotionCtrl_2(0x01, 0x01, 30, 0x00)
                    self.piper.JointCtrl(*j)
                    try:
                        js = self.piper.GetArmJointMsgs().joint_state
                        cur = [js.joint_1, js.joint_2, js.joint_3,
                               js.joint_4, js.joint_5, js.joint_6]
                        if max(abs(c) for c in cur) < 500:
                            settle += 1
                            if settle >= 15: break
                        else: settle = 0
                    except Exception: pass
                    time.sleep(0.01)
                self.log_signal.emit("홈 이동 완료")
            except Exception as e:
                self.log_signal.emit(f"홈 이동 오류: {e}")
            finally:
                self._following = False
                self.task_done_signal.emit()

        self._worker = threading.Thread(target=work, daemon=True)
        self._worker.start()

    # ── 그리퍼 ────────────────────────────────────────────

    def _gripper_cmd(self, angle):
        if not self.connected or self.piper is None:
            return
        effort = self.gripper_effort_spin.value()

        def work():
            end = time.time() + 1.0
            while time.time() < end:
                self.piper.GripperCtrl(angle, effort, 0x01, 0)
                time.sleep(0.005)
            self.log_signal.emit(f"그리퍼 {'열기' if angle > 0 else '닫기'} 완료")

        threading.Thread(target=work, daemon=True).start()

    def _on_gripper_open(self):
        self._gripper_cmd(25000)
        self.log("그리퍼 열기")

    def _on_gripper_close(self):
        self._gripper_cmd(0)
        self.log("그리퍼 닫기")

    # ── 설정 저장/복원 ─────────────────────────────────────

    def _settings(self):
        return QSettings("wego", "apriltag_follow")

    def _save_settings(self):
        s = self._settings()
        s.setValue("can", self.can_combo.currentText())
        s.setValue("tag_id", self.tag_id_spin.value())
        s.setValue("target_dist", self.target_dist_spin.value())
        s.setValue("gain", self.gain_spin.value())
        s.setValue("deadzone", self.deadzone_spin.value())
        s.setValue("max_step", self.max_step_spin.value())
        s.setValue("speed", self.speed_spin.value())
        s.setValue("map_x", self.map_x.currentText())
        s.setValue("map_y", self.map_y.currentText())
        s.setValue("map_z", self.map_z.currentText())
        s.setValue("gripper_effort", self.gripper_effort_spin.value())
        s.setValue("aim_nx", self._aim_norm[0])
        s.setValue("aim_ny", self._aim_norm[1])
        s.setValue("geometry", self.saveGeometry())

    def _restore_settings(self):
        s = self._settings()
        if s.contains("can"):
            self.can_combo.setCurrentText(s.value("can"))
        if s.contains("tag_id"):
            self.tag_id_spin.setValue(int(s.value("tag_id")))
        if s.contains("target_dist"):
            self.target_dist_spin.setValue(float(s.value("target_dist")))
        if s.contains("gain"):
            self.gain_spin.setValue(float(s.value("gain")))
        if s.contains("deadzone"):
            self.deadzone_spin.setValue(float(s.value("deadzone")))
        if s.contains("max_step"):
            self.max_step_spin.setValue(float(s.value("max_step")))
        if s.contains("speed"):
            self.speed_spin.setValue(int(s.value("speed")))
        if s.contains("map_x"):
            self.map_x.setCurrentText(s.value("map_x"))
        if s.contains("map_y"):
            self.map_y.setCurrentText(s.value("map_y"))
        if s.contains("map_z"):
            self.map_z.setCurrentText(s.value("map_z"))
        if s.contains("gripper_effort"):
            self.gripper_effort_spin.setValue(int(s.value("gripper_effort")))
        if s.contains("aim_nx"):
            nx = float(s.value("aim_nx"))
            ny = float(s.value("aim_ny"))
            self._aim_norm = (nx, ny)
            self.preview.aim_norm = (nx, ny)
            if abs(nx - 0.5) > 0.01 or abs(ny - 0.5) > 0.01:
                self.aim_label.setText(f"({nx:.2f}, {ny:.2f})")
                self.aim_label.setStyleSheet(
                    "font-family:monospace; font-size:11px; color:#e67e22;")
        if s.contains("geometry"):
            self.restoreGeometry(s.value("geometry"))

    # ── 로그 ──────────────────────────────────────────────

    def log(self, msg):
        self.log_signal.emit(msg)

    def _append_log(self, msg):
        from datetime import datetime
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{ts}] {msg}")
        sb = self.log_text.verticalScrollBar()
        sb.setValue(sb.maximum())

    def closeEvent(self, event):
        self._save_settings()
        self._on_stop()
        if self.piper and self.connected:
            try: self.piper.DisableArm(7)
            except Exception: pass
        event.accept()


# ── 진입점 ───────────────────────────────────────────────

def main():
    rclpy.init()
    ros_node = TagSubNode()
    executor = MultiThreadedExecutor()
    executor.add_node(ros_node)
    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = FollowUI(ros_node)
    win.show()
    ret = app.exec_()
    executor.shutdown()
    ros_node.destroy_node()
    rclpy.shutdown()
    sys.exit(ret)

if __name__ == "__main__":
    main()
