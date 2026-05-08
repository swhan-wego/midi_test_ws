#!/usr/bin/env python3
"""AprilTag 추적 → 로봇팔 접근 GUI (ROS2 + PyQt5 + Piper SDK)

wego_camera_ws의 apriltag_detector 노드가 발행하는 토픽을 구독하고,
감지된 AprilTag의 3D 위치를 기반으로 Midi/Piper 로봇팔을 접근시킵니다.

토픽:
  /apriltag/poses      (PoseArray)  — 태그 6DoF 포즈 (카메라 프레임)
  /apriltag/tag_info   (String)     — "id,x,y,z,qx,qy,qz,qw" CSV
  /apriltag/image      (Image)      — 감지 시각화 이미지

사용 방법:
  1. apriltag_detector 노드 실행 중인 상태에서 이 스크립트 실행
  2. 로봇 연결 (CAN 포트, Enable)
  3. 카메라→로봇 변환 파라미터 설정
  4. 타겟 태그 ID 선택
  5. [접근 시작] → 로봇이 태그 방향으로 이동

실행:
  python3 apriltag_approach_ui.py
"""

import os
import sys
import math
import time
import json
import threading
from typing import Optional, List, Tuple
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
import cv2                                         # cv2 먼저 import

os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)  # cv2가 설정한 Qt 경로 제거

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QLabel, QSpinBox, QDoubleSpinBox,
    QPushButton, QTextEdit, QComboBox, QSplitter,
    QCheckBox, QScrollArea, QMessageBox,
    QSizePolicy, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QImage, QPixmap

# ── ROS2 ──────────────────────────────────────────────────
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import PoseArray
from std_msgs.msg import String
from sensor_msgs.msg import Image, JointState
import tf2_ros

# ── Piper SDK ─────────────────────────────────────────────
from piper_sdk import C_PiperInterface

# ── 단위 변환 ─────────────────────────────────────────────

def mm_to_unit(mm: float) -> int:
    return int(mm * 1000)

def deg_to_unit(deg: float) -> int:
    return int(deg * 1000)

def rad_to_joint_unit(rad: float) -> int:
    return round(rad * 57295.7795)

# ── 변환 행렬 유틸 ────────────────────────────────────────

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

# ── Midi 기구학 ───────────────────────────────────────────

class MidiKinematics:
    JOINTS = [
        ((0, 0, 0.05), (0, 0, 0), -1),
        ((0, 0, 0.0235), (-1.5708, 0, 0), +1),
        ((-0.093969, -0.034202, 0), (0, 0, 0), +1),
        ((0.048137, -0.067619, -0.0055), (1.5708, 0, 0.61087), +1),
        ((-0.00046798, 0, 0.042485), (-1.5708, -0.61087, 0), +1),
        ((0.059991, 0.042458, 1.7436e-05), (1.5708, -0.012784, 2.1817), +1),
    ]
    TCP_OFFSET = (0, 0, 0.1)
    # URDF hand_camera_joint: Link6 → hand_camera_Link
    CAMERA_OFFSET = (-0.04, 0.0, 0.05)
    JOINT_LIMITS = [
        (-2.36, 2.36), (0.0, 2.62), (-3.67, 0.0),
        (-1.57, 1.57), (-3.14, 0.0), (-1.57, 1.57),
    ]
    MAX_REACH_M = 0.28

    @classmethod
    def _fk_matrix_link6(cls, q):
        """Base → Link6 전체 4×4 변환행렬 (URDF 프레임)"""
        T = np.eye(4)
        for i, ((ox, oy, oz), (r, p, y), axis_sign) in enumerate(cls.JOINTS):
            T = T @ _trans(ox, oy, oz) @ _rpy_matrix(r, p, y) @ _rot_z(axis_sign * q[i])
        return T

    @classmethod
    def _fk_raw(cls, q):
        T = cls._fk_matrix_link6(q)
        tx, ty, tz = cls.TCP_OFFSET
        T = T @ _trans(tx, ty, tz)
        return T[:3, 3]

    @classmethod
    def fk(cls, q):
        """사용자 좌표계: 로봇 전방=X, 좌=Y (URDF X↔Y 변환)"""
        raw = cls._fk_raw(q)
        return np.array([raw[1], raw[0], raw[2]])

    @classmethod
    def fk_camera_matrix(cls, q, fine_offset_m=(0, 0, 0)):
        """Base → Camera 4×4 변환행렬 (URDF 프레임)
        fine_offset_m: 미세 보정 (dx, dy, dz) 미터, Link6 기준
        """
        T = cls._fk_matrix_link6(q)
        cx, cy, cz = cls.CAMERA_OFFSET
        dx, dy, dz = fine_offset_m
        T = T @ _trans(cx + dx, cy + dy, cz + dz)
        return T

    @classmethod
    def ik(cls, target_xyz_m, q_init=None, max_iter=500):
        target = np.array(target_xyz_m, dtype=float)
        dist = np.linalg.norm(target)
        if dist > cls.MAX_REACH_M:
            return False, np.zeros(6), dist * 1000

        bounds = cls.JOINT_LIMITS
        if q_init is None:
            q_init = np.zeros(6)
        q_ref = np.array(q_init)

        def cost(q):
            pos_err = np.sum((cls.fk(q) - target) ** 2)
            reg = 1e-6 * np.sum((q - q_ref) ** 2)
            return pos_err + reg

        init_guesses = [
            q_ref.copy(), np.zeros(6),
            np.array([0.0, 1.0, -1.5, 0.0, -1.5, 0.0]),
            np.array([0.0, 0.5, -0.8, 0.0, -0.8, 0.0]),
            np.array([0.0, 1.5, -2.0, 0.0, -2.0, 0.0]),
        ]
        rng = np.random.RandomState(42)
        for _ in range(5):
            q0 = q_ref + rng.uniform(-0.3, 0.3, 6)
            q0 = np.clip(q0, [lo for lo, hi in bounds], [hi for lo, hi in bounds])
            init_guesses.append(q0)

        best_q, best_err = None, float("inf")
        for q0 in init_guesses:
            result = minimize(cost, q0, method="SLSQP", bounds=bounds,
                              options={"maxiter": max_iter, "ftol": 1e-15})
            err = np.linalg.norm(cls.fk(result.x) - target)
            if err < best_err:
                best_err = err
                best_q = result.x.copy()
            if best_err < 0.001:
                break
        return best_err < 0.002, best_q, best_err * 1000

# ── 태그 정보 ─────────────────────────────────────────────

@dataclass
class TagInfo:
    tag_id: int
    x: float   # meters, camera frame
    y: float
    z: float
    qx: float
    qy: float
    qz: float
    qw: float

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

# ── ROS2 노드 ─────────────────────────────────────────────

class AprilTagSubNode(Node):
    # URDF 기준 관절/프레임 이름
    JOINT_NAMES = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
    DEFAULT_BASE_FRAME = 'base_link'
    DEFAULT_CAM_FRAME = 'hand_camera_Link'

    def __init__(self):
        super().__init__('apriltag_approach_ui')
        self.tags: List[TagInfo] = []
        self.tag_image: Optional[np.ndarray] = None
        self._lock = threading.Lock()

        # AprilTag 토픽 구독
        self.create_subscription(String, '/apriltag/tag_info', self._tag_info_cb, 10)
        self.create_subscription(Image, '/apriltag/image', self._image_cb, 10)

        # TF2
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # JointState 퍼블리시 (robot_state_publisher 가 TF로 변환)
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)

        self.get_logger().info("AprilTag 토픽 구독 + TF2 리스너 시작")

    # ── 콜백 ─────────────────────────

    def _tag_info_cb(self, msg):
        tags = parse_tag_info(msg.data)
        with self._lock:
            self.tags = tags

    def _image_cb(self, msg):
        try:
            if msg.encoding in ('bgr8', 'rgb8'):
                img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                    msg.height, msg.width, 3)
                if msg.encoding == 'rgb8':
                    img = img[:, :, ::-1].copy()
            elif msg.encoding == 'mono8':
                gray = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                    msg.height, msg.width)
                img = np.stack([gray]*3, axis=-1)
            else:
                return
            with self._lock:
                self.tag_image = img
        except Exception:
            pass

    # ── 접근자 ────────────────────────

    def get_tags(self) -> List[TagInfo]:
        with self._lock:
            return list(self.tags)

    def get_image(self) -> Optional[np.ndarray]:
        with self._lock:
            return self.tag_image.copy() if self.tag_image is not None else None

    # ── JointState 퍼블리시 ──────────

    def publish_joint_states(self, positions_rad: list):
        """SDK에서 읽은 관절각(rad)을 /joint_states로 발행"""
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.JOINT_NAMES
        msg.position = list(positions_rad)
        self.joint_pub.publish(msg)

    # ── TF 조회 ──────────────────────

    def lookup_tag_in_base(self, cam_x, cam_y, cam_z,
                           base_frame=None, cam_frame=None):
        """카메라 프레임의 태그 좌표를 base 프레임으로 변환 (TF2)

        Returns: (success, x_m, y_m, z_m)
        """
        base_frame = base_frame or self.DEFAULT_BASE_FRAME
        cam_frame = cam_frame or self.DEFAULT_CAM_FRAME
        try:
            trans = self.tf_buffer.lookup_transform(
                base_frame, cam_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.1),
            )
            t = trans.transform.translation
            r = trans.transform.rotation
            # 쿼터니언 → 회전행렬
            qx, qy, qz, qw = r.x, r.y, r.z, r.w
            R = np.array([
                [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
                [2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
                [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
            ])
            p = np.array([cam_x, cam_y, cam_z])
            result = R @ p + np.array([t.x, t.y, t.z])
            return True, result[0], result[1], result[2]
        except (tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            return False, 0.0, 0.0, 0.0

    def is_tf_available(self, base_frame=None, cam_frame=None) -> bool:
        base_frame = base_frame or self.DEFAULT_BASE_FRAME
        cam_frame = cam_frame or self.DEFAULT_CAM_FRAME
        return self.tf_buffer.can_transform(
            base_frame, cam_frame, rclpy.time.Time(),
            timeout=rclpy.duration.Duration(seconds=0.0),
        )

# ── 유틸 ──────────────────────────────────────────────────

def ndarray_to_qpixmap(img_bgr: np.ndarray, max_w: int = 640, max_h: int = 480) -> QPixmap:
    h, w = img_bgr.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
    h, w = img_bgr.shape[:2]
    rgb = img_bgr[:, :, ::-1].copy()
    qi = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qi)

# ── 워커 스레드 ───────────────────────────────────────────

class WorkerThread(threading.Thread):
    def __init__(self, func, *args, **kwargs):
        super().__init__(daemon=True)
        self.func = func
        self.args = args
        self.kwargs = kwargs
        self._stop_event = threading.Event()

    def run(self):
        self.func(*self.args, stop_event=self._stop_event, **self.kwargs)

    def request_stop(self):
        self._stop_event.set()

# ── 메인 UI ───────────────────────────────────────────────

class AprilTagApproachUI(QMainWindow):
    log_signal = pyqtSignal(str)
    tags_signal = pyqtSignal(list)      # List[TagInfo]
    image_signal = pyqtSignal(object)   # np.ndarray or None
    task_done_signal = pyqtSignal()

    def __init__(self, ros_node: AprilTagSubNode):
        super().__init__()
        self.setWindowTitle("AprilTag 추적 → 로봇팔 접근")
        self.setMinimumSize(1200, 750)
        self.resize(1400, 850)

        self.ros_node = ros_node
        self.piper: Optional[C_PiperInterface] = None
        self.connected = False
        self._worker: Optional[WorkerThread] = None
        self._approach_active = False
        self.last_ik_q = None
        self._joint_offsets_deg = [0.0] * 6

        self.log_signal.connect(self._append_log)
        self.tags_signal.connect(self._update_tags_table)
        self.image_signal.connect(self._update_preview)
        self.task_done_signal.connect(self._on_task_done)

        self._init_ui()
        self._load_joint_cal()
        self._start_ros_poll()

    # ── UI 구성 ────────────────────────────────────────────

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        self.status_label = QLabel("● 로봇 미연결 | ROS2 토픽 수신 대기")
        self.status_label.setStyleSheet(
            "color: gray; font-weight: bold; font-size: 13px; padding: 2px;"
        )
        root.addWidget(self.status_label)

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
        left_lay.addWidget(self._build_robot_group())
        left_lay.addWidget(self._build_transform_group())
        left_lay.addWidget(self._build_approach_group())
        left_lay.addStretch()
        left_scroll.setWidget(left_w)
        left_scroll.setMinimumWidth(280)
        left_scroll.setMaximumWidth(360)
        hsplit.addWidget(left_scroll)

        # 오른쪽 패널
        right_w = QWidget()
        right_lay = QVBoxLayout(right_w)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(4)

        # 프리뷰
        self.preview_label = QLabel("apriltag/image 대기 중...")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet("background: #1a1a1a; color: #aaa; font-size: 13px;")
        self.preview_label.setMinimumSize(640, 400)
        self.preview_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right_lay.addWidget(self.preview_label)

        # 태그 테이블
        tag_group = QGroupBox("감지된 태그")
        tag_lay = QVBoxLayout(tag_group)
        self.tag_table = QTableWidget(0, 5)
        self.tag_table.setHorizontalHeaderLabels(["ID", "X(mm)", "Y(mm)", "Z(mm)", "거리(mm)"])
        self.tag_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tag_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tag_table.setMaximumHeight(150)
        tag_lay.addWidget(self.tag_table)
        right_lay.addWidget(tag_group)

        # 로그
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

    def _build_robot_group(self):
        g = QGroupBox("로봇 연결")
        grid = QGridLayout(g)

        grid.addWidget(QLabel("CAN:"), 0, 0)
        self.can_combo = QComboBox()
        self.can_combo.setEditable(True)
        self.can_combo.addItems(["can0", "can1"])
        grid.addWidget(self.can_combo, 0, 1)

        self.btn_connect = QPushButton("연결 + Enable")
        self.btn_connect.setStyleSheet(
            "font-weight: bold; padding: 8px; background-color: #2ecc71; color: white;"
        )
        self.btn_connect.clicked.connect(self._on_connect)
        grid.addWidget(self.btn_connect, 1, 0)

        self.btn_disconnect = QPushButton("연결 해제")
        self.btn_disconnect.clicked.connect(self._on_disconnect)
        self.btn_disconnect.setEnabled(False)
        grid.addWidget(self.btn_disconnect, 1, 1)

        # 현재 TCP 위치
        self.tcp_label = QLabel("TCP: ---")
        self.tcp_label.setStyleSheet("font-family: monospace; font-size: 11px;")
        grid.addWidget(self.tcp_label, 2, 0, 1, 2)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_transform_group(self):
        g = QGroupBox("TF 좌표 변환")
        lay = QVBoxLayout(g)

        info = QLabel(
            "① 축 매핑: 디텍터 광학→URDF 링크 프레임\n"
            "② TF2: 링크→베이스 (robot_state_publisher)\n"
            "③ 미세 보정: 결과에 더하기"
        )
        info.setStyleSheet("color: #555; font-size: 10px;")
        info.setWordWrap(True)
        lay.addWidget(info)

        grid = QGridLayout()
        row = 0

        # TF 상태 표시
        grid.addWidget(QLabel("TF 상태:"), row, 0)
        self.tf_status_label = QLabel("대기")
        self.tf_status_label.setStyleSheet(
            "font-weight: bold; color: gray; font-size: 11px;"
        )
        grid.addWidget(self.tf_status_label, row, 1)
        row += 1

        # 프레임 이름
        grid.addWidget(QLabel("Base 프레임:"), row, 0)
        self.base_frame_edit = QComboBox()
        self.base_frame_edit.setEditable(True)
        self.base_frame_edit.addItems(["base_link"])
        grid.addWidget(self.base_frame_edit, row, 1)
        row += 1

        grid.addWidget(QLabel("Camera 프레임:"), row, 0)
        self.cam_frame_edit = QComboBox()
        self.cam_frame_edit.setEditable(True)
        self.cam_frame_edit.addItems(["hand_camera_Link"])
        grid.addWidget(self.cam_frame_edit, row, 1)
        row += 1

        # 축 매핑 (광학 프레임 → URDF 링크 프레임)
        sep1 = QLabel("── 광학→링크 축 매핑 ──")
        sep1.setStyleSheet("color: #888; font-size: 10px;")
        grid.addWidget(sep1, row, 0, 1, 2)
        row += 1

        # 표준 광학(Z전방,X우,Y하) → ROS 링크(X전방,Y좌,Z상)
        # link_X = opt_Z, link_Y = -opt_X, link_Z = -opt_Y
        axis_defaults = [
            ("광학 X →", "-Y"),   # 카메라 우(+X) → 링크 -Y (좌가 +Y)
            ("광학 Y →", "-Z"),   # 카메라 하(+Y) → 링크 -Z (상이 +Z)
            ("광학 Z →", "+X"),   # 카메라 전방(+Z) → 링크 +X (전방)
        ]
        self.axis_combos = []
        for label_text, default in axis_defaults:
            grid.addWidget(QLabel(label_text), row, 0)
            combo = QComboBox()
            combo.addItems(["+X", "-X", "+Y", "-Y", "+Z", "-Z"])
            combo.setCurrentText(default)
            grid.addWidget(combo, row, 1)
            self.axis_combos.append(combo)
            row += 1

        # 미세 보정 (mm)
        sep2 = QLabel("── 미세 보정 (mm) ──")
        sep2.setStyleSheet("color: #888; font-size: 10px;")
        grid.addWidget(sep2, row, 0, 1, 2)
        row += 1

        self.tf_fine_spins = {}
        for name, default in [("dX", 0.0), ("dY", 0.0), ("dZ", 0.0)]:
            grid.addWidget(QLabel(f"{name}:"), row, 0)
            spin = QDoubleSpinBox()
            spin.setRange(-100, 100)
            spin.setDecimals(1)
            spin.setSingleStep(1.0)
            spin.setValue(default)
            grid.addWidget(spin, row, 1)
            self.tf_fine_spins[name] = spin
            row += 1

        lay.addLayout(grid)
        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_approach_group(self):
        g = QGroupBox("접근 제어")
        lay = QVBoxLayout(g)

        # 타겟 태그 ID
        id_row = QHBoxLayout()
        id_row.addWidget(QLabel("타겟 태그 ID:"))
        self.target_id_spin = QSpinBox()
        self.target_id_spin.setRange(0, 999)
        self.target_id_spin.setValue(0)
        id_row.addWidget(self.target_id_spin)
        lay.addLayout(id_row)

        # 접근 거리 오프셋
        dist_row = QHBoxLayout()
        dist_row.addWidget(QLabel("접근 거리 (mm):"))
        self.approach_dist_spin = QDoubleSpinBox()
        self.approach_dist_spin.setRange(0, 200)
        self.approach_dist_spin.setValue(30.0)
        self.approach_dist_spin.setDecimals(1)
        self.approach_dist_spin.setToolTip("태그에서 이 거리만큼 떨어진 지점까지 접근")
        dist_row.addWidget(self.approach_dist_spin)
        lay.addLayout(dist_row)

        # 속도
        spd_row = QHBoxLayout()
        spd_row.addWidget(QLabel("이동 속도 (%):"))
        self.speed_spin = QSpinBox()
        self.speed_spin.setRange(1, 100)
        self.speed_spin.setValue(30)
        spd_row.addWidget(self.speed_spin)
        lay.addLayout(spd_row)

        # 연속 추적
        self.continuous_check = QCheckBox("연속 추적 (실시간 따라가기)")
        lay.addWidget(self.continuous_check)

        # 접근 버튼
        self.btn_approach = QPushButton("접근 시작")
        self.btn_approach.setStyleSheet(
            "font-weight: bold; padding: 10px; background-color: #3498db; color: white;"
        )
        self.btn_approach.clicked.connect(self._on_approach)
        self.btn_approach.setEnabled(False)
        lay.addWidget(self.btn_approach)

        self.btn_stop = QPushButton("정지")
        self.btn_stop.setStyleSheet(
            "font-weight: bold; padding: 10px; background-color: #e74c3c; color: white;"
        )
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_stop.setEnabled(False)
        lay.addWidget(self.btn_stop)

        self.btn_home = QPushButton("홈 위치")
        self.btn_home.clicked.connect(self._on_home)
        self.btn_home.setEnabled(False)
        lay.addWidget(self.btn_home)

        # 접근 상태
        self.approach_status = QLabel("")
        self.approach_status.setStyleSheet("font-weight: bold; font-size: 12px;")
        self.approach_status.setAlignment(Qt.AlignCenter)
        self.approach_status.setWordWrap(True)
        lay.addWidget(self.approach_status)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    # ── ROS2 폴링 ──────────────────────────────────────────

    def _start_ros_poll(self):
        self._ros_timer = QTimer()
        self._ros_timer.setInterval(100)  # 10Hz
        self._ros_timer.timeout.connect(self._ros_poll)
        self._ros_timer.start()

    def _ros_poll(self):
        tags = self.ros_node.get_tags()
        if tags:
            self.tags_signal.emit(tags)
        img = self.ros_node.get_image()
        if img is not None:
            self.image_signal.emit(img)

        # JointState 퍼블리시 + TCP 위치 업데이트
        if self.connected and self.piper:
            try:
                q_rad = self._read_calibrated_joints_rad()
                # /joint_states 발행 → robot_state_publisher → TF
                self.ros_node.publish_joint_states(q_rad)
                tcp = MidiKinematics.fk(q_rad) * 1000
                self.tcp_label.setText(
                    f"TCP: X={tcp[0]:.1f} Y={tcp[1]:.1f} Z={tcp[2]:.1f} mm"
                )
            except Exception:
                pass

        # TF 상태 업데이트
        base_frame, cam_frame = self._get_frame_names()
        if self.ros_node.is_tf_available(base_frame, cam_frame):
            self.tf_status_label.setText("OK")
            self.tf_status_label.setStyleSheet(
                "font-weight: bold; color: #27ae60; font-size: 11px;"
            )
        else:
            self.tf_status_label.setText("TF 없음")
            self.tf_status_label.setStyleSheet(
                "font-weight: bold; color: #e74c3c; font-size: 11px;"
            )

    # ── 태그 테이블 업데이트 ────────────────────────────────

    def _update_tags_table(self, tags: list):
        self.tag_table.setRowCount(len(tags))
        for row, t in enumerate(tags):
            x_mm = t.x * 1000
            y_mm = t.y * 1000
            z_mm = t.z * 1000
            dist = math.sqrt(x_mm**2 + y_mm**2 + z_mm**2)
            for col, val in enumerate([
                str(t.tag_id), f"{x_mm:.1f}", f"{y_mm:.1f}", f"{z_mm:.1f}", f"{dist:.1f}"
            ]):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignCenter)
                self.tag_table.setItem(row, col, item)

        # 상태 업데이트
        n = len(tags)
        ids = [t.tag_id for t in tags]
        conn = "연결됨" if self.connected else "미연결"
        self.status_label.setText(
            f"● 로봇: {conn} | 태그 {n}개 감지: {ids}"
        )
        color = "#27ae60" if self.connected and n > 0 else ("gray" if not self.connected else "#e67e22")
        self.status_label.setStyleSheet(
            f"color: {color}; font-weight: bold; font-size: 13px; padding: 2px;"
        )

    def _update_preview(self, img):
        if img is None:
            return
        pw = self.preview_label.width()
        ph = self.preview_label.height()
        px = ndarray_to_qpixmap(img, pw, ph)
        self.preview_label.setPixmap(px)

    # ── 관절 캘리브레이션 ──────────────────────────────────

    def _load_joint_cal(self):
        cal_path = os.path.join(os.path.dirname(__file__), "joint_cal.json")
        try:
            with open(cal_path, "r") as f:
                data = json.load(f)
            self._joint_offsets_deg = data.get("joint_offsets_deg", [0.0]*6)
            self.log(f"관절 오프셋 로드: {self._joint_offsets_deg}")
        except Exception:
            self.log("joint_cal.json 없음, 오프셋 0 사용")

    def _read_raw_joints_deg(self):
        js = self.piper.GetArmJointMsgs().joint_state
        raw = [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6]
        return [j / 1000.0 for j in raw]

    def _read_calibrated_joints_rad(self):
        raw_deg = self._read_raw_joints_deg()
        return [math.radians(raw_deg[i] + self._joint_offsets_deg[i]) for i in range(6)]

    def _get_joint_offsets_rad(self):
        return [math.radians(d) for d in self._joint_offsets_deg]

    # ── 카메라→로봇 좌표 변환 (TF2) ─────────────────────────

    def _get_frame_names(self):
        base = self.base_frame_edit.currentText().strip() or "base_link"
        cam = self.cam_frame_edit.currentText().strip() or "hand_camera_Link"
        return base, cam

    def _optical_to_link(self, opt_x, opt_y, opt_z):
        """광학 프레임 좌표 → URDF 링크 프레임 좌표 (축 매핑 적용)

        combo[i]는 "광학 i축 → 링크 ?축" 의미.
        예: combo[0]="−Y" → 광학 X가 링크 −Y로 매핑 → link_Y = −opt_X
        """
        opt_vals = [opt_x, opt_y, opt_z]
        link = [0.0, 0.0, 0.0]
        axis_idx = {'X': 0, 'Y': 1, 'Z': 2}

        for i, combo in enumerate(self.axis_combos):
            txt = combo.currentText()          # e.g. "-Y"
            sign = 1 if txt.startswith('+') else -1
            target = axis_idx[txt[-1]]         # 링크 축 인덱스
            link[target] = sign * opt_vals[i]  # 광학 i축 값 → 링크 target축

        return link[0], link[1], link[2]

    def _cam_to_robot(self, cam_x, cam_y, cam_z):
        """카메라 좌표(m) → 로봇 base 사용자 좌표(mm)

        ① 축 매핑: 디텍터 광학 프레임 → URDF 링크 프레임
        ② TF2: hand_camera_Link → base_link
        ③ 미세 보정
        """
        # ① 광학 → 링크
        lx, ly, lz = self._optical_to_link(cam_x, cam_y, cam_z)

        # ② TF
        base_frame, cam_frame = self._get_frame_names()
        ok, bx, by, bz = self.ros_node.lookup_tag_in_base(
            lx, ly, lz, base_frame, cam_frame
        )
        if not ok:
            return None

        # ③ 미세 보정 (mm)
        dx = self.tf_fine_spins["dX"].value()
        dy = self.tf_fine_spins["dY"].value()
        dz = self.tf_fine_spins["dZ"].value()

        # URDF → 사용자 좌표 (전방=X, 좌=Y)
        rx_mm = by * 1000 + dx
        ry_mm = bx * 1000 + dy
        rz_mm = bz * 1000 + dz

        return (rx_mm, ry_mm, rz_mm)

    # ── 로봇 연결 ──────────────────────────────────────────

    def _on_connect(self):
        can = self.can_combo.currentText().strip() or "can0"
        self.log(f"연결: {can}")
        self.btn_connect.setEnabled(False)

        def _connect(stop_event):
            try:
                piper = C_PiperInterface(can_name=can)
                piper.ConnectPort()
                start = time.time()
                while time.time() - start < 10:
                    if stop_event.is_set():
                        return
                    ok = (
                        piper.GetArmLowSpdInfoMsgs().motor_1.foc_status.driver_enable_status
                        and piper.GetArmLowSpdInfoMsgs().motor_2.foc_status.driver_enable_status
                        and piper.GetArmLowSpdInfoMsgs().motor_3.foc_status.driver_enable_status
                        and piper.GetArmLowSpdInfoMsgs().motor_4.foc_status.driver_enable_status
                        and piper.GetArmLowSpdInfoMsgs().motor_5.foc_status.driver_enable_status
                        and piper.GetArmLowSpdInfoMsgs().motor_6.foc_status.driver_enable_status
                    )
                    piper.EnableArm(7)
                    if ok:
                        break
                    time.sleep(0.5)
                else:
                    self.log_signal.emit("Enable 시간 초과")
                    self.task_done_signal.emit()
                    return
                self.piper = piper
                self.connected = True
                self.log_signal.emit(f"연결 + Enable 완료: {can}, 초기 위치로 이동...")

                # 초기 위치(홈)로 이동
                j = [0, 0, 0, 0, 0, 0]
                deadline = time.time() + 10
                settle = 0
                while time.time() < deadline and not stop_event.is_set():
                    piper.MotionCtrl_2(0x01, 0x01, 30, 0x00)
                    piper.JointCtrl(*j)
                    try:
                        js = piper.GetArmJointMsgs().joint_state
                        cur = [js.joint_1, js.joint_2, js.joint_3,
                               js.joint_4, js.joint_5, js.joint_6]
                        if max(abs(c) for c in cur) < 500:
                            settle += 1
                            if settle >= 15:
                                break
                        else:
                            settle = 0
                    except Exception:
                        pass
                    time.sleep(0.01)
                self.log_signal.emit("초기 위치 이동 완료")
                self.task_done_signal.emit()
            except Exception as e:
                self.log_signal.emit(f"연결 오류: {e}")
                self.task_done_signal.emit()

        self._worker = WorkerThread(_connect)
        self._worker.start()

    def _on_disconnect(self):
        self._on_stop()
        if self.piper:
            try:
                self.piper.DisableArm(7)
            except Exception:
                pass
            self.piper = None
        self.connected = False
        self.log("연결 해제")
        self._on_task_done()

    def _on_task_done(self):
        self.btn_connect.setEnabled(not self.connected)
        self.btn_disconnect.setEnabled(self.connected)
        self.btn_approach.setEnabled(self.connected and not self._approach_active)
        self.btn_stop.setEnabled(self._approach_active)
        self.btn_home.setEnabled(self.connected and not self._approach_active)

    # ── IK 이동 ────────────────────────────────────────────

    def _move_to_xyz_blocking(self, x_mm, y_mm, z_mm, speed, stop_event, timeout=8.0):
        """IK로 목표 XYZ(mm)로 이동. 블로킹."""
        piper = self.piper
        if piper is None:
            return False

        target_m = [x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0]
        try:
            q_current = np.array(self._read_calibrated_joints_rad())
        except Exception:
            q_current = self.last_ik_q

        success, q, err_mm = MidiKinematics.ik(target_m, q_current)
        if not success:
            self.log_signal.emit(
                f"IK 실패: 목표=({x_mm:.0f},{y_mm:.0f},{z_mm:.0f})mm, 오차={err_mm:.1f}mm"
            )
            return False

        self.last_ik_q = q
        offsets_rad = self._get_joint_offsets_rad()
        q_raw = [q[i] - offsets_rad[i] for i in range(6)]
        j = [rad_to_joint_unit(a) for a in q_raw]

        deadline = time.time() + timeout
        settle = 0
        while time.time() < deadline:
            if stop_event.is_set():
                return False
            piper.MotionCtrl_2(0x01, 0x01, speed, 0x00)
            piper.JointCtrl(*j)
            try:
                js = piper.GetArmJointMsgs().joint_state
                cur = [js.joint_1, js.joint_2, js.joint_3,
                       js.joint_4, js.joint_5, js.joint_6]
                max_err = max(abs(cur[i] - j[i]) for i in range(6))
                if max_err < 500:
                    settle += 1
                    if settle >= 15:
                        return True
                else:
                    settle = 0
            except Exception:
                pass
            time.sleep(0.01)
        return True

    # ── 접근 제어 ──────────────────────────────────────────

    def _on_approach(self):
        if not self.connected or self.piper is None:
            return
        self._approach_active = True
        self._on_task_done()
        self.approach_status.setText("접근 중...")
        self.approach_status.setStyleSheet("color: #3498db; font-weight: bold; font-size: 12px;")

        target_id = self.target_id_spin.value()
        speed = self.speed_spin.value()
        approach_dist = self.approach_dist_spin.value()
        continuous = self.continuous_check.isChecked()

        def _approach_loop(stop_event):
            try:
                while not stop_event.is_set():
                    tags = self.ros_node.get_tags()
                    target_tag = None
                    for t in tags:
                        if t.tag_id == target_id:
                            target_tag = t
                            break

                    if target_tag is None:
                        self.log_signal.emit(f"태그 ID {target_id} 미감지, 대기...")
                        time.sleep(0.5)
                        continue

                    # ① 축 매핑 (광학 → 링크)
                    lx, ly, lz = self._optical_to_link(
                        target_tag.x, target_tag.y, target_tag.z
                    )

                    # ② TF + 미세보정 → 로봇 좌표
                    result = self._cam_to_robot(
                        target_tag.x, target_tag.y, target_tag.z
                    )
                    if result is None:
                        self.log_signal.emit("TF 변환 실패 — robot_state_publisher 실행 확인")
                        time.sleep(1.0)
                        continue
                    rx, ry, rz = result

                    # 접근 오프셋: 태그 방향 벡터에서 approach_dist만큼 뒤로
                    dist = math.sqrt(rx**2 + ry**2 + rz**2)
                    if dist < 1.0:
                        self.log_signal.emit("태그 거리 너무 가까움, 대기...")
                        time.sleep(0.5)
                        continue

                    # 태그 방향으로 approach_dist 전 지점
                    scale = max(0, (dist - approach_dist)) / dist
                    goal_x = rx * scale
                    goal_y = ry * scale
                    goal_z = rz * scale

                    self.log_signal.emit(
                        f"태그{target_id}: opt=({target_tag.x*1000:.0f},{target_tag.y*1000:.0f},{target_tag.z*1000:.0f}) "
                        f"link=({lx*1000:.0f},{ly*1000:.0f},{lz*1000:.0f}) "
                        f"robot=({rx:.0f},{ry:.0f},{rz:.0f}) "
                        f"goal=({goal_x:.0f},{goal_y:.0f},{goal_z:.0f})"
                    )

                    ok = self._move_to_xyz_blocking(
                        goal_x, goal_y, goal_z, speed, stop_event, timeout=5.0
                    )

                    if ok:
                        self.log_signal.emit("접근 완료")
                        self.approach_status.setText(
                            f"태그 {target_id} 접근 완료\n"
                            f"({goal_x:.0f}, {goal_y:.0f}, {goal_z:.0f}) mm"
                        )

                    if not continuous:
                        break

                    time.sleep(0.3)

            except Exception as e:
                self.log_signal.emit(f"접근 오류: {e}")
            finally:
                self._approach_active = False
                self.task_done_signal.emit()

        self._worker = WorkerThread(_approach_loop)
        self._worker.start()

    def _on_stop(self):
        if self._worker and self._worker.is_alive():
            self._worker.request_stop()
        self._approach_active = False
        self.approach_status.setText("정지됨")
        self.approach_status.setStyleSheet("color: gray; font-weight: bold; font-size: 12px;")
        self._on_task_done()

    def _on_home(self):
        if not self.connected or self.piper is None:
            return
        self._approach_active = True
        self._on_task_done()

        speed = self.speed_spin.value()

        def _go_home(stop_event):
            try:
                j = [0, 0, 0, 0, 0, 0]
                deadline = time.time() + 10
                settle = 0
                while time.time() < deadline and not stop_event.is_set():
                    self.piper.MotionCtrl_2(0x01, 0x01, speed, 0x00)
                    self.piper.JointCtrl(*j)
                    try:
                        js = self.piper.GetArmJointMsgs().joint_state
                        cur = [js.joint_1, js.joint_2, js.joint_3,
                               js.joint_4, js.joint_5, js.joint_6]
                        if max(abs(c) for c in cur) < 500:
                            settle += 1
                            if settle >= 15:
                                break
                        else:
                            settle = 0
                    except Exception:
                        pass
                    time.sleep(0.01)
                self.log_signal.emit("홈 위치 이동 완료")
            except Exception as e:
                self.log_signal.emit(f"홈 이동 오류: {e}")
            finally:
                self._approach_active = False
                self.task_done_signal.emit()

        self._worker = WorkerThread(_go_home)
        self._worker.start()

    # ── 로그 ───────────────────────────────────────────────

    def log(self, msg: str):
        self.log_signal.emit(msg)

    def _append_log(self, msg: str):
        from datetime import datetime
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{ts}] {msg}")
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )

    # ── 종료 ───────────────────────────────────────────────

    def closeEvent(self, event):
        self._on_stop()
        if self.piper and self.connected:
            try:
                self.piper.DisableArm(7)
            except Exception:
                pass
        event.accept()


# ── 진입점 ────────────────────────────────────────────────

def main():
    rclpy.init()
    ros_node = AprilTagSubNode()

    # ROS2 spin을 별도 스레드에서 실행
    executor = MultiThreadedExecutor()
    executor.add_node(ros_node)
    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = AprilTagApproachUI(ros_node)
    win.show()

    ret = app.exec_()
    executor.shutdown()
    ros_node.destroy_node()
    rclpy.shutdown()
    sys.exit(ret)


if __name__ == "__main__":
    main()
