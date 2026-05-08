#!/usr/bin/env python3
"""Piper / Midi 로봇팔 Pick-Up 제어 GUI (PyQt5)

Piper: EndPoseCtrl (카테시안) 사용
Midi:  JointCtrl + 수치 역기구학(IK) 사용 (Midi 펌웨어가 EndPoseCtrl 미지원)
"""

import sys
import time
import math
import threading
import numpy as np
from scipy.optimize import minimize
import json
import os
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QGridLayout,
    QLabel,
    QDoubleSpinBox,
    QSpinBox,
    QPushButton,
    QTextEdit,
    QComboBox,
    QSplitter,
    QScrollArea,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QSettings
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QSizePolicy

from piper_sdk import C_PiperInterface

# ── 변환 유틸 ────────────────────────────────────────────


def mm_to_unit(mm: float) -> int:
    return int(mm * 1000)


def deg_to_unit(deg: float) -> int:
    return int(deg * 1000)


def rad_to_joint_unit(rad: float) -> int:
    return round(rad * 57295.7795)


# ── 변환 행렬 유틸 ───────────────────────────────────────


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]])


def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]])


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def _trans(x, y, z):
    T = np.eye(4)
    T[0, 3], T[1, 3], T[2, 3] = x, y, z
    return T


def _rpy_matrix(r, p, y):
    return _rot_z(y) @ _rot_y(p) @ _rot_x(r)


# ── Midi 순기구학 / 역기구학 (xacro 기반) ────────────────


class MidiKinematics:
    # xacro 기반 조인트 파라미터 (수정본이 올바름)
    # (origin_xyz, origin_rpy, axis_sign)
    JOINTS = [
        ((0, 0, 0.05), (0, 0, 0), -1),
        ((0, 0, 0.0235), (-1.5708, 0, 0), +1),
        ((-0.093969, -0.034202, 0), (0, 0, 0), +1),       # J3: xacro axis +1
        ((0.048137, -0.067619, -0.0055), (1.5708, 0, 0.61087), +1),
        ((-0.00046798, 0, 0.042485), (-1.5708, -0.61087, 0), +1),  # J5: xacro axis +1
        ((0.059991, 0.042458, 1.7436e-05), (1.5708, -0.012784, 2.1817), +1),
    ]
    TCP_OFFSET = (0, 0, 0.1)
    JOINT_LIMITS = [
        (-2.36, 2.36),
        (0.0, 2.62),
        (-3.67, 0.0),
        (-1.57, 1.57),
        (-3.14, 0.0),
        (-1.57, 1.57),
    ]
    # 워크스페이스 대략 한계 (base_link 원점 기준, 미터)
    MAX_REACH_M = 0.28
    MIN_REACH_M = 0.03

    @classmethod
    def _fk_raw(cls, q):
        """URDF 좌표계 기준 FK (내부용)"""
        T = np.eye(4)
        for i, ((ox, oy, oz), (r, p, y), axis_sign) in enumerate(cls.JOINTS):
            T = T @ _trans(ox, oy, oz) @ _rpy_matrix(r, p, y) @ _rot_z(axis_sign * q[i])
        tx, ty, tz = cls.TCP_OFFSET
        T = T @ _trans(tx, ty, tz)
        return T[:3, 3]

    @classmethod
    def fk(cls, q):
        """사용자 좌표계 FK: 로봇 전방=X, 좌=Y (URDF X↔Y 변환)"""
        raw = cls._fk_raw(q)
        return np.array([raw[1], raw[0], raw[2]])

    @classmethod
    def ik(cls, target_xyz_m, q_init=None, max_iter=500):
        """사용자 좌표계 (X=전방, Y=좌) 기준 IK"""
        target = np.array(target_xyz_m, dtype=float)

        # 워크스페이스 사전 검사 (base 원점에서 거리)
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

        # 여러 초기값으로 시도 (multi-start)
        init_guesses = [
            q_ref.copy(),
            np.zeros(6),
            np.array([0.0, 1.0, -1.5, 0.0, -1.5, 0.0]),
            np.array([0.0, 0.5, -0.8, 0.0, -0.8, 0.0]),
            np.array([0.0, 1.5, -2.0, 0.0, -2.0, 0.0]),
            np.array([1.0, 0.5, -1.0, 0.5, -1.0, 0.0]),
            np.array([-1.0, 0.5, -1.0, -0.5, -1.0, 0.0]),
        ]
        # q_init 주변 랜덤 섭동 추가
        rng = np.random.RandomState(42)
        for _ in range(5):
            q0 = q_ref + rng.uniform(-0.3, 0.3, 6)
            q0 = np.clip(q0, [lo for lo, hi in bounds], [hi for lo, hi in bounds])
            init_guesses.append(q0)

        best_q = None
        best_err = float("inf")
        for q0 in init_guesses:
            result = minimize(
                cost,
                q0,
                method="SLSQP",
                bounds=bounds,
                options={"maxiter": max_iter, "ftol": 1e-15},
            )
            err = np.linalg.norm(cls.fk(result.x) - target)
            if err < best_err:
                best_err = err
                best_q = result.x.copy()
            if best_err < 0.001:
                break

        return best_err < 0.002, best_q, best_err * 1000


# ── 로봇별 기구 규격 ────────────────────────────────────

ROBOT_SPECS = {
    "Midi": {
        "description": "Midi (소형 6DOF, JointCtrl)",
        "use_joint_ctrl": True,
        "joint_limits_deg": [
            (-135.2, 135.2),
            (0.0, 150.1),
            (-210.3, 0.0),
            (-90.0, 90.0),
            (-180.0, 0.0),
            (-90.0, 90.0),
        ],
        "home_joints_deg": [0, 0, 0, 0, 0, 0],
        "max_reach_mm": 280.0,
        "coord_range": {
            "x": (-300, 300),
            "y": (-300, 300),
            "z": (0, 350),
            "rx": (-180, 180),
            "ry": (-180, 180),
            "rz": (-180, 180),
        },
        "default_pose": {
            "x": 50.0,
            "y": 0.0,
            "z": 200.0,
            "rx": 0.0,
            "ry": 85.0,
            "rz": 0.0,
        },
        "approach_height": 60.0,
        "lift_height": 80.0,
        "gripper_max_mm": 30.0,
        "gripper_default_open_mm": 25.0,
        "gripper_default_effort": 800,
        "default_transit_speed": 50,
        "default_approach_speed": 30,
    },
    "Piper": {
        "description": "Piper (표준 6DOF, EndPoseCtrl)",
        "use_joint_ctrl": False,
        "joint_limits_deg": [
            (-150.0, 150.0),
            (0.0, 180.0),
            (-170.0, 0.0),
            (-100.0, 100.0),
            (-70.0, 70.0),
            (-120.0, 120.0),
        ],
        "home_joints_deg": [0, 0, 0, 0, 0, 0],
        "max_reach_mm": 600.0,
        "coord_range": {
            "x": (-700, 700),
            "y": (-700, 700),
            "z": (0, 700),
            "rx": (-180, 180),
            "ry": (-180, 180),
            "rz": (-180, 180),
        },
        "default_pose": {
            "x": 200.0,
            "y": 0.0,
            "z": 50.0,
            "rx": 0.0,
            "ry": 85.0,
            "rz": 0.0,
        },
        "approach_height": 150.0,
        "lift_height": 200.0,
        "gripper_max_mm": 70.0,
        "gripper_default_open_mm": 50.0,
        "gripper_default_effort": 1000,
        "default_transit_speed": 50,
        "default_approach_speed": 30,
    },
}

# ── 공통 버튼 스타일 ─────────────────────────────────────

_BTN_STYLE = "font-weight: bold; padding: 12px 8px; font-size: 13px; min-height: 36px;"


class RobotWorker(threading.Thread):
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


class PiperPickUpUI(QMainWindow):
    log_signal = pyqtSignal(str)
    status_signal = pyqtSignal(str, str)
    task_done_signal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.piper = None
        self.connected = False
        self.worker = None
        self.current_robot = "Midi"
        self.last_ik_q = None
        self._jog_active = False
        self._jog_target = None  # 조그 누적 좌표 [x, y, z] mm
        self.log_signal.connect(self._append_log)
        self.status_signal.connect(self._set_status)
        self.task_done_signal.connect(self._on_task_done)
        self._init_ui()
        self._apply_robot_spec()
        self._load_settings()
        self._start_feedback_timer()

    # ── UI 구성 (가로 2단 레이아웃) ──────────────────────

    @staticmethod
    def _fix_group_height(group):
        """GroupBox 높이를 내용에 맞게 고정 (창 리사이즈 시 찌그러짐 방지)"""
        group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

    def _init_ui(self):
        self.setWindowTitle("Piper / Midi Pick-Up Controller")
        self.setMinimumSize(1200, 800)
        self.resize(1300, 900)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(2)

        # 상태 표시줄
        self.status_label = QLabel("● 미연결")
        self.status_label.setStyleSheet(
            "color: gray; font-weight: bold; font-size: 14px; padding: 0px; margin: 0px;"
        )
        self.status_label.setFixedHeight(20)
        root.addWidget(self.status_label)

        # ── 가로 스플리터: 왼쪽(설정) | 오른쪽(제어+로그) ──
        hsplit = QSplitter(Qt.Horizontal)
        root.addWidget(hsplit)

        # ===================== 왼쪽 패널 (스크롤) =====================
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(4)

        # ── 연결 ──
        conn_group = QGroupBox("연결")
        conn_grid = QGridLayout(conn_group)
        conn_grid.addWidget(QLabel("로봇:"), 0, 0)
        self.robot_combo = QComboBox()
        self.robot_combo.addItems(["Midi", "Piper"])
        self.robot_combo.currentTextChanged.connect(self._on_robot_changed)
        conn_grid.addWidget(self.robot_combo, 0, 1)
        conn_grid.addWidget(QLabel("CAN:"), 0, 2)
        self.can_port_input = QComboBox()
        self.can_port_input.setEditable(True)
        self.can_port_input.addItems(["can0", "can1"])
        conn_grid.addWidget(self.can_port_input, 0, 3)
        self.btn_connect = QPushButton("연결")
        self.btn_connect.clicked.connect(self._on_connect)
        conn_grid.addWidget(self.btn_connect, 1, 0, 1, 2)
        self.btn_disconnect = QPushButton("연결 해제")
        self.btn_disconnect.clicked.connect(self._on_disconnect)
        self.btn_disconnect.setEnabled(False)
        conn_grid.addWidget(self.btn_disconnect, 1, 2, 1, 2)
        self.robot_info_label = QLabel()
        self.robot_info_label.setStyleSheet("color: #555; font-size: 11px;")
        self.robot_info_label.setWordWrap(True)
        conn_grid.addWidget(self.robot_info_label, 2, 0, 1, 4)
        self._fix_group_height(conn_group)
        left_layout.addWidget(conn_group)

        # ── 목표 좌표 ──
        coord_group = QGroupBox("목표 좌표")
        coord_grid = QGridLayout(coord_group)
        labels = ["X (mm)", "Y (mm)", "Z (mm)", "RX (°)", "RY (°)", "RZ (°)"]
        self.coord_spins = []
        for i, label in enumerate(labels):
            row, col = divmod(i, 3)
            coord_grid.addWidget(QLabel(label), row * 2, col)
            spin = QDoubleSpinBox()
            spin.setDecimals(1)
            spin.setSingleStep(1.0)
            spin.setSuffix(" mm" if i < 3 else " °")
            coord_grid.addWidget(spin, row * 2 + 1, col)
            self.coord_spins.append(spin)
        self._fix_group_height(coord_group)
        left_layout.addWidget(coord_group)

        # ── 관절 캘리브레이션 (각도 오프셋) ──
        cal_group = QGroupBox("관절 캘리브레이션 (각도 오프셋)")
        cal_layout = QVBoxLayout(cal_group)
        cal_layout.setSpacing(3)

        # 관절별 오프셋 입력
        cal_grid = QGridLayout()
        self.joint_offset_spins = []
        for i in range(6):
            cal_grid.addWidget(QLabel(f"J{i+1}"), 0, i)
            spin = QDoubleSpinBox()
            spin.setRange(-30.0, 30.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.1)
            spin.setValue(0.0)
            spin.setSuffix("°")
            spin.setStyleSheet("font-size: 11px;")
            cal_grid.addWidget(spin, 1, i)
            self.joint_offset_spins.append(spin)
        cal_layout.addLayout(cal_grid)

        # 현재 raw 각도 표시
        raw_row = QHBoxLayout()
        raw_row.addWidget(QLabel("Raw:"))
        self.joint_raw_labels = []
        for i in range(6):
            lbl = QLabel("---")
            lbl.setStyleSheet("font-size: 10px; color: #888;")
            lbl.setAlignment(Qt.AlignCenter)
            raw_row.addWidget(lbl)
            self.joint_raw_labels.append(lbl)
        cal_layout.addLayout(raw_row)

        # 버튼
        cal_btn_row = QHBoxLayout()
        btn_zero_all = QPushButton("현재 위치를 전체 0°로 설정")
        btn_zero_all.setStyleSheet(
            "font-size: 11px; padding: 4px; font-weight: bold; background-color: #1976D2; color: white;"
        )
        btn_zero_all.clicked.connect(self._on_cal_zero_all)
        cal_btn_row.addWidget(btn_zero_all)

        btn_cal_reset = QPushButton("오프셋 초기화")
        btn_cal_reset.setStyleSheet("font-size: 11px; padding: 4px;")
        btn_cal_reset.clicked.connect(self._on_cal_reset)
        cal_btn_row.addWidget(btn_cal_reset)
        cal_layout.addLayout(cal_btn_row)

        cal_btn_row2 = QHBoxLayout()
        btn_save_cal = QPushButton("저장")
        btn_save_cal.setStyleSheet("font-size: 10px; padding: 3px;")
        btn_save_cal.clicked.connect(self._on_cal_save)
        cal_btn_row2.addWidget(btn_save_cal)
        btn_load_cal = QPushButton("불러오기")
        btn_load_cal.setStyleSheet("font-size: 10px; padding: 3px;")
        btn_load_cal.clicked.connect(self._on_cal_load)
        cal_btn_row2.addWidget(btn_load_cal)
        cal_btn_row2.addStretch()

        cal_tip = QLabel(
            "보정각 = raw각도 + 오프셋. 토크OFF 후 알려진 자세로 놓고 '0°로 설정' 사용"
        )
        cal_tip.setStyleSheet("color: #888; font-size: 10px;")
        cal_tip.setWordWrap(True)
        cal_btn_row2.addWidget(cal_tip)
        cal_layout.addLayout(cal_btn_row2)

        self._fix_group_height(cal_group)
        left_layout.addWidget(cal_group)

        # ── 파라미터 ──
        param_group = QGroupBox("파라미터")
        pg = QGridLayout(param_group)
        pg.addWidget(QLabel("접근 높이(mm)"), 0, 0)
        self.approach_height_spin = QDoubleSpinBox()
        self.approach_height_spin.setRange(5, 400)
        pg.addWidget(self.approach_height_spin, 0, 1)
        pg.addWidget(QLabel("리프트 높이(mm)"), 0, 2)
        self.lift_height_spin = QDoubleSpinBox()
        self.lift_height_spin.setRange(5, 400)
        pg.addWidget(self.lift_height_spin, 0, 3)
        pg.addWidget(QLabel("이동 속도(%)"), 1, 0)
        self.transit_speed_spin = QSpinBox()
        self.transit_speed_spin.setRange(1, 100)
        pg.addWidget(self.transit_speed_spin, 1, 1)
        pg.addWidget(QLabel("접근 속도(%)"), 1, 2)
        self.approach_speed_spin = QSpinBox()
        self.approach_speed_spin.setRange(1, 100)
        pg.addWidget(self.approach_speed_spin, 1, 3)
        pg.addWidget(QLabel("그리퍼 열림(mm)"), 2, 0)
        self.gripper_open_spin = QDoubleSpinBox()
        pg.addWidget(self.gripper_open_spin, 2, 1)
        pg.addWidget(QLabel("그리퍼 힘"), 2, 2)
        self.gripper_effort_spin = QSpinBox()
        self.gripper_effort_spin.setRange(0, 5000)
        pg.addWidget(self.gripper_effort_spin, 2, 3)
        pg.addWidget(QLabel("이동 모드"), 3, 0)
        self.move_mode_combo = QComboBox()
        self.move_mode_combo.addItems([
            "Z먼저 → XY (안전)",
            "XY먼저 → Z",
            "동시 이동",
        ])
        self.move_mode_combo.setCurrentIndex(0)
        pg.addWidget(self.move_mode_combo, 3, 1, 1, 3)
        self._fix_group_height(param_group)
        left_layout.addWidget(param_group)

        # ── 조인트 리미트 ──
        jl_group = QGroupBox("조인트 리미트")
        jl_grid = QGridLayout(jl_group)
        self.joint_limit_labels = []
        for i in range(6):
            jl_grid.addWidget(QLabel(f"J{i+1}"), 0, i)
            lbl = QLabel("---")
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("font-size: 11px; color: #444;")
            jl_grid.addWidget(lbl, 1, i)
            self.joint_limit_labels.append(lbl)
        self._fix_group_height(jl_group)
        left_layout.addWidget(jl_group)

        # ── 현재 위치 피드백 ──
        fb_group = QGroupBox("현재 위치")
        fb_grid = QGridLayout(fb_group)
        fb_grid.setSpacing(2)

        # 행0: FK 계산 위치 (관절각도 기반 직접 계산)
        fb_grid.addWidget(QLabel("FK계산"), 0, 0)
        self.fk_labels = []
        for i, t in enumerate(["X", "Y", "Z"]):
            fb_grid.addWidget(QLabel(t), 0, i * 2 + 1)
            val = QLabel("---")
            val.setAlignment(Qt.AlignCenter)
            val.setStyleSheet("font-weight: bold; font-size: 12px; color: #1565C0;")
            fb_grid.addWidget(val, 0, i * 2 + 2)
            self.fk_labels.append(val)

        # 행1: SDK 반환 위치 (GetArmEndPoseMsgs)
        fb_grid.addWidget(QLabel("SDK"), 1, 0)
        self.sdk_labels = []
        for i, t in enumerate(["X", "Y", "Z"]):
            fb_grid.addWidget(QLabel(t), 1, i * 2 + 1)
            val = QLabel("---")
            val.setAlignment(Qt.AlignCenter)
            val.setStyleSheet("font-weight: bold; font-size: 12px; color: #666;")
            fb_grid.addWidget(val, 1, i * 2 + 2)
            self.sdk_labels.append(val)

        # 행2: 관절 각도
        fb_grid.addWidget(QLabel("관절(°)"), 2, 0)
        self.joint_labels = []
        for i in range(6):
            fb_grid.addWidget(QLabel(f"J{i+1}"), 2, i + 1)
            val = QLabel("---")
            val.setAlignment(Qt.AlignCenter)
            val.setStyleSheet("font-weight: bold; font-size: 11px;")
            fb_grid.addWidget(val, 3, i + 1)
            self.joint_labels.append(val)

        self._fix_group_height(fb_group)
        left_layout.addWidget(fb_group)

        left_layout.addStretch()
        left_scroll.setWidget(left)
        hsplit.addWidget(left_scroll)

        # ===================== 오른쪽 패널 =====================
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)

        # ── 제어 버튼 (큰 버튼) ──
        ctrl_group = QGroupBox("제어")
        ctrl_grid = QGridLayout(ctrl_group)
        ctrl_grid.setSpacing(6)

        self.btn_enable = QPushButton("로봇 Enable\n(토크 ON)")
        self.btn_enable.setStyleSheet(
            f"background-color: #4CAF50; color: white; {_BTN_STYLE}"
        )
        self.btn_enable.clicked.connect(self._on_enable)
        ctrl_grid.addWidget(self.btn_enable, 0, 0)

        self.btn_disable = QPushButton("로봇 Disable\n(토크 OFF)")
        self.btn_disable.setStyleSheet(
            f"background-color: #f44336; color: white; {_BTN_STYLE}"
        )
        self.btn_disable.clicked.connect(self._on_disable)
        ctrl_grid.addWidget(self.btn_disable, 0, 1)

        self.btn_home = QPushButton("초기위치로 이동")
        self.btn_home.setStyleSheet(
            f"background-color: #9C27B0; color: white; {_BTN_STYLE}"
        )
        self.btn_home.clicked.connect(self._on_go_home)
        ctrl_grid.addWidget(self.btn_home, 0, 2)

        self.btn_pick = QPushButton("▶  Pick Up 시작")
        self.btn_pick.setStyleSheet(
            f"background-color: #2196F3; color: white; {_BTN_STYLE} font-size: 15px; min-height: 48px;"
        )
        self.btn_pick.clicked.connect(self._on_pick_up)
        ctrl_grid.addWidget(self.btn_pick, 1, 0, 1, 2)

        self.btn_stop = QPushButton("■  정지\n(토크 Disable)")
        self.btn_stop.setStyleSheet(
            f"background-color: #FF9800; color: white; {_BTN_STYLE} font-size: 15px; min-height: 48px;"
        )
        self.btn_stop.clicked.connect(self._on_stop)
        ctrl_grid.addWidget(self.btn_stop, 1, 2)

        self.btn_gripper_open = QPushButton("그리퍼 열기")
        self.btn_gripper_open.setStyleSheet(
            f"background-color: #607D8B; color: white; {_BTN_STYLE}"
        )
        self.btn_gripper_open.clicked.connect(self._on_gripper_open)
        ctrl_grid.addWidget(self.btn_gripper_open, 2, 0)

        self.btn_gripper_close = QPushButton("그리퍼 닫기")
        self.btn_gripper_close.setStyleSheet(
            f"background-color: #607D8B; color: white; {_BTN_STYLE}"
        )
        self.btn_gripper_close.clicked.connect(self._on_gripper_close)
        ctrl_grid.addWidget(self.btn_gripper_close, 2, 1)

        self.btn_move_to = QPushButton("좌표로 이동\n(Pick 없이)")
        self.btn_move_to.setStyleSheet(
            f"background-color: #00796B; color: white; {_BTN_STYLE}"
        )
        self.btn_move_to.clicked.connect(self._on_move_to)
        ctrl_grid.addWidget(self.btn_move_to, 2, 2)

        self._fix_group_height(ctrl_group)
        right_layout.addWidget(ctrl_group)

        # ── 로그 ──
        log_group = QGroupBox("로그")
        log_layout = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Monospace", 10))
        log_layout.addWidget(self.log_text)
        btn_clear_log = QPushButton("로그 지우기")
        btn_clear_log.clicked.connect(self.log_text.clear)
        log_layout.addWidget(btn_clear_log)
        right_layout.addWidget(log_group)

        hsplit.addWidget(right)

        # ===================== 수동 조작 패널 =====================
        jog_widget = QWidget()
        jog_layout = QVBoxLayout(jog_widget)
        jog_layout.setContentsMargins(0, 0, 0, 0)
        jog_layout.setSpacing(4)

        # ── XY 십자 버튼 ──
        xy_group = QGroupBox("XY 수동 조작 (로봇 기준)")
        xy_grid = QGridLayout(xy_group)
        xy_grid.setSpacing(4)

        _JOG_BTN = "font-weight: bold; font-size: 16px; min-width: 50px; min-height: 50px;"

        btn_y_plus = QPushButton("Y+\n◀")
        btn_y_plus.setStyleSheet(f"background-color: #1976D2; color: white; {_JOG_BTN}")
        btn_y_plus.pressed.connect(lambda: self._jog_start(0, 1, 0))
        btn_y_plus.released.connect(self._jog_stop)
        xy_grid.addWidget(btn_y_plus, 1, 0)

        btn_x_plus = QPushButton("X+\n▲")
        btn_x_plus.setStyleSheet(f"background-color: #388E3C; color: white; {_JOG_BTN}")
        btn_x_plus.pressed.connect(lambda: self._jog_start(1, 0, 0))
        btn_x_plus.released.connect(self._jog_stop)
        xy_grid.addWidget(btn_x_plus, 0, 1)

        btn_x_minus = QPushButton("X−\n▼")
        btn_x_minus.setStyleSheet(f"background-color: #388E3C; color: white; {_JOG_BTN}")
        btn_x_minus.pressed.connect(lambda: self._jog_start(-1, 0, 0))
        btn_x_minus.released.connect(self._jog_stop)
        xy_grid.addWidget(btn_x_minus, 2, 1)

        btn_y_minus = QPushButton("Y−\n▶")
        btn_y_minus.setStyleSheet(f"background-color: #1976D2; color: white; {_JOG_BTN}")
        btn_y_minus.pressed.connect(lambda: self._jog_start(0, -1, 0))
        btn_y_minus.released.connect(self._jog_stop)
        xy_grid.addWidget(btn_y_minus, 1, 2)

        # 중앙에 현재 XY 표시
        self.jog_xy_label = QLabel("X: ---\nY: ---")
        self.jog_xy_label.setAlignment(Qt.AlignCenter)
        self.jog_xy_label.setStyleSheet("font-size: 11px; font-weight: bold;")
        xy_grid.addWidget(self.jog_xy_label, 1, 1)

        self._fix_group_height(xy_group)
        jog_layout.addWidget(xy_group)

        # ── Z 상하 버튼 ──
        z_group = QGroupBox("Z 수동 조작")
        z_grid = QGridLayout(z_group)
        z_grid.setSpacing(4)

        btn_z_up = QPushButton("Z+ ▲")
        btn_z_up.setStyleSheet(f"background-color: #F57C00; color: white; {_JOG_BTN} min-height: 45px;")
        btn_z_up.pressed.connect(lambda: self._jog_start(0, 0, 1))
        btn_z_up.released.connect(self._jog_stop)
        z_grid.addWidget(btn_z_up, 0, 0)

        self.jog_z_label = QLabel("Z: ---")
        self.jog_z_label.setAlignment(Qt.AlignCenter)
        self.jog_z_label.setStyleSheet("font-size: 12px; font-weight: bold;")
        z_grid.addWidget(self.jog_z_label, 0, 1)

        btn_z_down = QPushButton("Z− ▼")
        btn_z_down.setStyleSheet(f"background-color: #F57C00; color: white; {_JOG_BTN} min-height: 45px;")
        btn_z_down.pressed.connect(lambda: self._jog_start(0, 0, -1))
        btn_z_down.released.connect(self._jog_stop)
        z_grid.addWidget(btn_z_down, 1, 0)

        self._fix_group_height(z_group)
        jog_layout.addWidget(z_group)

        # ── 이동 스텝 설정 ──
        step_group = QGroupBox("이동 스텝")
        step_grid = QGridLayout(step_group)
        step_grid.addWidget(QLabel("스텝(mm)"), 0, 0)
        self.jog_step_spin = QDoubleSpinBox()
        self.jog_step_spin.setRange(1.0, 50.0)
        self.jog_step_spin.setValue(5.0)
        self.jog_step_spin.setSingleStep(1.0)
        self.jog_step_spin.setSuffix(" mm")
        step_grid.addWidget(self.jog_step_spin, 0, 1)
        step_grid.addWidget(QLabel("속도(%)"), 1, 0)
        self.jog_speed_spin = QSpinBox()
        self.jog_speed_spin.setRange(1, 100)
        self.jog_speed_spin.setValue(30)
        step_grid.addWidget(self.jog_speed_spin, 1, 1)
        self._fix_group_height(step_group)
        jog_layout.addWidget(step_group)

        jog_layout.addStretch()
        hsplit.addWidget(jog_widget)

        hsplit.setSizes([400, 480, 280])

        self._set_buttons_enabled(False)

    # ── 로봇 규격 적용 ───────────────────────────────────

    def _on_robot_changed(self, robot_name: str):
        if self.connected:
            self.log("연결 중에는 로봇을 변경할 수 없습니다.")
            self.robot_combo.blockSignals(True)
            self.robot_combo.setCurrentText(self.current_robot)
            self.robot_combo.blockSignals(False)
            return
        self.current_robot = robot_name
        self._apply_robot_spec()
        self.log(f"로봇 변경: {robot_name}")

    def _apply_robot_spec(self):
        spec = ROBOT_SPECS[self.current_robot]
        ctrl_type = "JointCtrl+IK" if spec["use_joint_ctrl"] else "EndPoseCtrl"
        self.robot_info_label.setText(
            f"{spec['description']}  |  도달 ~{spec['max_reach_mm']:.0f}mm  |  "
            f"그리퍼 0~{spec['gripper_max_mm']:.0f}mm  |  {ctrl_type}"
        )
        coord_keys = ["x", "y", "z", "rx", "ry", "rz"]
        for i, key in enumerate(coord_keys):
            lo, hi = spec["coord_range"][key]
            self.coord_spins[i].setRange(lo, hi)
            self.coord_spins[i].setValue(spec["default_pose"][key])
        self.approach_height_spin.setValue(spec["approach_height"])
        self.lift_height_spin.setValue(spec["lift_height"])
        self.transit_speed_spin.setValue(spec["default_transit_speed"])
        self.approach_speed_spin.setValue(spec["default_approach_speed"])
        self.gripper_open_spin.setRange(0, spec["gripper_max_mm"])
        self.gripper_open_spin.setValue(spec["gripper_default_open_mm"])
        self.gripper_effort_spin.setValue(spec["gripper_default_effort"])
        for i, (lo, hi) in enumerate(spec["joint_limits_deg"]):
            self.joint_limit_labels[i].setText(f"{lo:.1f}°~{hi:.1f}°")
        self.setWindowTitle(f"{self.current_robot} Pick-Up Controller")
        self.last_ik_q = None
        self._jog_target = None

    # ── 로깅 / 상태 ─────────────────────────────────────

    def log(self, msg: str):
        self.log_signal.emit(msg)

    def _append_log(self, msg: str):
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {msg}")
        sb = self.log_text.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _set_status(self, text: str, color: str):
        self.status_label.setText(f"● {text}")
        self.status_label.setStyleSheet(
            f"color: {color}; font-weight: bold; font-size: 14px;"
        )

    def _set_buttons_enabled(self, enabled: bool):
        for btn in [
            self.btn_enable,
            self.btn_disable,
            self.btn_pick,
            self.btn_stop,
            self.btn_gripper_open,
            self.btn_gripper_close,
            self.btn_move_to,
            self.btn_home,
        ]:
            btn.setEnabled(enabled)

    # ── 피드백 타이머 ────────────────────────────────────

    def _start_feedback_timer(self):
        self.fb_timer = QTimer(self)
        self.fb_timer.timeout.connect(self._update_feedback)
        self.fb_timer.start(200)

    def _update_feedback(self):
        if not self.connected or self.piper is None:
            return
        try:
            # raw 관절 각도 읽기
            raw_deg = self._read_raw_joints_deg()
            offsets_deg = self._get_joint_offsets_deg()

            # 보정된 관절 각도
            cal_deg = [raw_deg[i] + offsets_deg[i] for i in range(6)]
            cal_rad = [math.radians(d) for d in cal_deg]

            # 보정된 각도 표시
            for i, d in enumerate(cal_deg):
                self.joint_labels[i].setText(f"{d:.1f}")

            # raw 각도 표시 (캘리브레이션 섹션)
            for i, d in enumerate(raw_deg):
                self.joint_raw_labels[i].setText(f"{d:.1f}")

            # FK 계산 위치 (보정된 관절각도 사용)
            fk_pos = MidiKinematics.fk(cal_rad)
            fk_mm = [fk_pos[i] * 1000 for i in range(3)]
            for i in range(3):
                self.fk_labels[i].setText(f"{fk_mm[i]:.1f}")

            # 수동 조작 패널 현재 위치 표시
            self.jog_xy_label.setText(f"X:{fk_mm[0]:.0f}\nY:{fk_mm[1]:.0f}")
            self.jog_z_label.setText(f"Z: {fk_mm[2]:.0f}")

            # SDK 반환 위치 (GetArmEndPoseMsgs, 펌웨어 계산)
            ep = self.piper.GetArmEndPoseMsgs().end_pose
            self.sdk_labels[0].setText(f"{ep.X_axis / 1000.0:.1f}")
            self.sdk_labels[1].setText(f"{ep.Y_axis / 1000.0:.1f}")
            self.sdk_labels[2].setText(f"{ep.Z_axis / 1000.0:.1f}")
        except Exception:
            pass

    # ── 연결 / 해제 ──────────────────────────────────────

    def _on_connect(self):
        port = self.can_port_input.currentText().strip()
        if not port:
            self.log("CAN 포트를 입력하세요.")
            return
        try:
            self.log(f"[{self.current_robot}] '{port}' 연결 시도 중...")
            self.piper = C_PiperInterface(can_name=port)
            self.piper.ConnectPort()
            self.connected = True
            self._set_buttons_enabled(True)
            self.btn_connect.setEnabled(False)
            self.btn_disconnect.setEnabled(True)
            self.robot_combo.setEnabled(False)
            self.status_signal.emit(
                f"{self.current_robot} 연결됨 (Disabled)", "#FF9800"
            )
            self.log(f"[{self.current_robot}] '{port}' 연결 성공!")
        except Exception as e:
            self.log(f"연결 실패: {e}")

    def _on_disconnect(self):
        if self.piper:
            try:
                self.piper.DisconnectPort()
            except Exception:
                pass
        self.piper = None
        self.connected = False
        self._set_buttons_enabled(False)
        self.btn_connect.setEnabled(True)
        self.btn_disconnect.setEnabled(False)
        self.robot_combo.setEnabled(True)
        self.status_signal.emit("미연결", "gray")
        for v in (
            self.fk_labels + self.sdk_labels + self.joint_labels + self.joint_raw_labels
        ):
            v.setText("---")
        self.log("연결 해제됨.")

    # ── Enable / Disable ─────────────────────────────────

    def _on_enable(self):
        if not self.piper:
            return
        self.log(f"[{self.current_robot}] Enable 중...")

        def _enable():
            try:
                start = time.time()
                while True:
                    if time.time() - start > 10:
                        self.log("Enable 시간 초과!")
                        return
                    ok = (
                        self.piper.GetArmLowSpdInfoMsgs().motor_1.foc_status.driver_enable_status
                        and self.piper.GetArmLowSpdInfoMsgs().motor_2.foc_status.driver_enable_status
                        and self.piper.GetArmLowSpdInfoMsgs().motor_3.foc_status.driver_enable_status
                        and self.piper.GetArmLowSpdInfoMsgs().motor_4.foc_status.driver_enable_status
                        and self.piper.GetArmLowSpdInfoMsgs().motor_5.foc_status.driver_enable_status
                        and self.piper.GetArmLowSpdInfoMsgs().motor_6.foc_status.driver_enable_status
                    )
                    self.piper.EnableArm(7)
                    self.piper.GripperCtrl(0, 1000, 0x01, 0)
                    if ok:
                        break
                    time.sleep(0.5)
                self.log(f"[{self.current_robot}] Enable 완료!")
                self.status_signal.emit(
                    f"{self.current_robot} 활성 (Enabled)", "#4CAF50"
                )
            except Exception as e:
                self.log(f"Enable 실패: {e}")

        threading.Thread(target=_enable, daemon=True).start()

    def _on_disable(self):
        if not self.piper:
            return
        try:
            self.piper.DisableArm(7)
            self.log(f"[{self.current_robot}] Disable (토크 OFF)")
            self.status_signal.emit(
                f"{self.current_robot} 연결됨 (Disabled)", "#FF9800"
            )
        except Exception as e:
            self.log(f"Disable 실패: {e}")

    # ── 그리퍼 ───────────────────────────────────────────

    def _gripper_cmd(self, angle_val, effort, duration=1.0):
        """그리퍼 명령을 일정 시간 연속 전송"""
        def _send():
            end_time = time.time() + duration
            while time.time() < end_time:
                self.piper.GripperCtrl(angle_val, effort, 0x01, 0)
                time.sleep(0.005)
        threading.Thread(target=_send, daemon=True).start()

    def _on_gripper_open(self):
        if not self.piper:
            return
        open_val = int(self.gripper_open_spin.value() * 1000)
        effort = self.gripper_effort_spin.value()
        self._gripper_cmd(open_val, effort)
        self.log(f"그리퍼 열기: {self.gripper_open_spin.value():.1f}mm, 토크: {effort*0.001:.1f}N·m")

    def _on_gripper_close(self):
        if not self.piper:
            return
        effort = self.gripper_effort_spin.value()
        self._gripper_cmd(0, effort)
        self.log(f"그리퍼 닫기, 토크: {effort*0.001:.1f}N·m")

    # ── 초기위치로 이동 ──────────────────────────────────

    def _on_go_home(self):
        if not self.piper:
            return
        if self.worker and self.worker.is_alive():
            self.log("이미 동작 중입니다.")
            return
        self.log(f"[{self.current_robot}] 초기위치로 이동...")
        self._set_action_buttons(False)
        self._jog_target = None  # 조그 누적 좌표 리셋

        spec = ROBOT_SPECS[self.current_robot]
        home_deg = spec["home_joints_deg"]
        speed = self.transit_speed_spin.value()

        offsets_deg = self._get_joint_offsets_deg()

        def _go_home(stop_event=None):
            try:
                # home은 보정된 0° → raw = home - offset
                j = [deg_to_unit(home_deg[i] - offsets_deg[i]) for i in range(6)]
                end_time = time.time() + 8.0
                settle_count = 0
                while time.time() < end_time:
                    if stop_event and stop_event.is_set():
                        self.log("정지됨.")
                        break
                    self.piper.MotionCtrl_2(0x01, 0x01, speed, 0x00)
                    self.piper.JointCtrl(j[0], j[1], j[2], j[3], j[4], j[5])
                    try:
                        js = self.piper.GetArmJointMsgs().joint_state
                        cur = [js.joint_1, js.joint_2, js.joint_3,
                               js.joint_4, js.joint_5, js.joint_6]
                        max_err = max(abs(cur[i] - j[i]) for i in range(6))
                        if max_err < 300:
                            settle_count += 1
                            if settle_count >= 20:
                                break
                        else:
                            settle_count = 0
                    except Exception:
                        pass
                    time.sleep(0.005)
                self.log("초기위치 이동 완료")
            except Exception as e:
                self.log(f"초기위치 이동 오류: {e}")
            finally:
                self.task_done_signal.emit()

        self.worker = RobotWorker(_go_home)
        self.worker.start()

    # ── 로봇 이동 (Midi: JointCtrl, Piper: EndPoseCtrl) ──

    # ── 관절 캘리브레이션 기능 ──────────────────────────

    def _get_joint_offsets_deg(self):
        """관절 오프셋 값(°) 리스트 반환"""
        return [self.joint_offset_spins[i].value() for i in range(6)]

    def _get_joint_offsets_rad(self):
        """관절 오프셋 값(rad) 리스트 반환"""
        return [math.radians(self.joint_offset_spins[i].value()) for i in range(6)]

    def _read_raw_joints_deg(self):
        """SDK에서 raw 관절 각도(°) 읽기"""
        js = self.piper.GetArmJointMsgs().joint_state
        raw = [js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6]
        return [j / 1000.0 for j in raw]

    def _read_calibrated_joints_rad(self):
        """보정된 관절 각도(rad) 읽기: raw + offset"""
        raw_deg = self._read_raw_joints_deg()
        offsets_deg = self._get_joint_offsets_deg()
        return [math.radians(raw_deg[i] + offsets_deg[i]) for i in range(6)]

    def _on_cal_zero_all(self):
        """현재 raw 각도의 부호 반전을 오프셋으로 설정 → 보정 후 0°가 됨"""
        if not self.connected or self.piper is None:
            self.log("로봇이 연결되지 않았습니다.")
            return
        try:
            raw_deg = self._read_raw_joints_deg()
        except Exception as e:
            self.log(f"관절 각도 읽기 실패: {e}")
            return
        for i in range(6):
            self.joint_offset_spins[i].setValue(-raw_deg[i])
        parts = [f"J{i+1}={-raw_deg[i]:+.2f}°" for i in range(6)]
        self.log(f"전체 0° 설정 완료: {', '.join(parts)}")

    def _on_cal_reset(self):
        for i in range(6):
            self.joint_offset_spins[i].setValue(0.0)
        self.log("관절 오프셋 초기화됨 (전부 0°)")

    def _on_cal_save(self):
        path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "joint_cal.json"
        )
        data = {"joint_offsets_deg": self._get_joint_offsets_deg()}
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        self.log(f"관절 캘리브레이션 저장: {path}")

    def _on_cal_load(self):
        path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "joint_cal.json"
        )
        if not os.path.exists(path):
            self.log(f"파일 없음: {path}")
            return
        with open(path, "r") as f:
            data = json.load(f)
        offsets = data.get("joint_offsets_deg", [0] * 6)
        for i in range(6):
            self.joint_offset_spins[i].setValue(offsets[i])
        parts = [f"J{i+1}={offsets[i]:+.2f}°" for i in range(6)]
        self.log(f"관절 캘리브레이션 불러옴: {', '.join(parts)}")

    def _move_robot(
        self,
        piper,
        x_mm,
        y_mm,
        z_mm,
        rx_deg,
        ry_deg,
        rz_deg,
        move_mode,
        speed,
        duration,
        stop_event=None,
    ):
        spec = ROBOT_SPECS[self.current_robot]

        if spec["use_joint_ctrl"]:
            target_m = [x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0]
            # 현재 관절 각도를 IK 초기값으로 사용
            try:
                q_current = np.array(self._read_calibrated_joints_rad())
            except Exception:
                q_current = self.last_ik_q
            success, q, err_mm = MidiKinematics.ik(target_m, q_current)
            if not success:
                dist = math.sqrt(x_mm**2 + y_mm**2 + z_mm**2)
                self.log(
                    f"  IK 실패! 오차={err_mm:.1f}mm, 거리={dist:.0f}mm "
                    f"(목표: {x_mm:.0f}, {y_mm:.0f}, {z_mm:.0f})"
                )
                return False
            self.last_ik_q = q
            self.log(
                f"  IK 성공 ({err_mm:.2f}mm) → [{', '.join(f'{math.degrees(a):.1f}' for a in q)}]°"
            )
            # IK 결과는 보정된(true) 각도 → 로봇에 보내려면 오프셋을 빼야 함
            # 관계: calibrated = raw + offset → raw = calibrated - offset
            offsets_rad = self._get_joint_offsets_rad()
            q_raw = [q[i] - offsets_rad[i] for i in range(6)]
            j = [rad_to_joint_unit(a) for a in q_raw]
            end_time = time.time() + duration
            settle_count = 0
            while time.time() < end_time:
                if stop_event and stop_event.is_set():
                    return False
                piper.MotionCtrl_2(0x01, 0x01, speed, 0x00)
                piper.JointCtrl(j[0], j[1], j[2], j[3], j[4], j[5])
                # 도착 판정: 현재 관절 각도와 목표 비교
                try:
                    js = piper.GetArmJointMsgs().joint_state
                    cur = [js.joint_1, js.joint_2, js.joint_3,
                           js.joint_4, js.joint_5, js.joint_6]
                    max_err = max(abs(cur[i] - j[i]) for i in range(6))
                    if max_err < 300:  # 0.3° 이내
                        settle_count += 1
                        if settle_count >= 20:  # 0.1초간 안정
                            return True
                    else:
                        settle_count = 0
                except Exception:
                    pass
                time.sleep(0.005)
            return True
        else:
            X, Y, Z = mm_to_unit(x_mm), mm_to_unit(y_mm), mm_to_unit(z_mm)
            RX, RY, RZ = deg_to_unit(rx_deg), deg_to_unit(ry_deg), deg_to_unit(rz_deg)
            end_time = time.time() + duration
            settle_count = 0
            while time.time() < end_time:
                if stop_event and stop_event.is_set():
                    return False
                piper.MotionCtrl_2(0x01, move_mode, speed, 0x00)
                piper.EndPoseCtrl(X, Y, Z, RX, RY, RZ)
                try:
                    ep = piper.GetArmEndPoseMsgs().end_pose
                    err = math.sqrt((ep.X_axis - X)**2 + (ep.Y_axis - Y)**2 + (ep.Z_axis - Z)**2)
                    if err < 2000:  # 2mm 이내
                        settle_count += 1
                        if settle_count >= 10:
                            return True
                    else:
                        settle_count = 0
                except Exception:
                    pass
                time.sleep(0.01)
            return True

    # ── 시퀀스 이동 (모드별) ──────────────────────────────

    def _move_sequenced(self, piper, x, y, z, rx, ry, rz, speed, duration,
                        stop_event=None):
        """이동 모드에 따라 Z/XY 순서를 제어.
        0: Z먼저→XY, 1: XY먼저→Z, 2: 동시
        """
        mode = self.move_mode_combo.currentIndex()

        # 현재 위치 읽기
        try:
            cal_rad = self._read_calibrated_joints_rad()
            cur = MidiKinematics.fk(cal_rad) * 1000  # mm
            cur_x, cur_y, cur_z = cur[0], cur[1], cur[2]
        except Exception:
            cur_x, cur_y, cur_z = x, y, z

        half = duration / 2.0

        if mode == 0:
            # Z먼저 → XY
            if z > cur_z:
                # 올라가야 하면: Z먼저
                if not self._move_robot(piper, cur_x, cur_y, z, rx, ry, rz,
                                        0x00, speed, half, stop_event):
                    return False
                return self._move_robot(piper, x, y, z, rx, ry, rz,
                                        0x00, speed, half, stop_event)
            else:
                # 내려가야 하면: XY먼저 (바닥 충돌 방지)
                if not self._move_robot(piper, x, y, cur_z, rx, ry, rz,
                                        0x00, speed, half, stop_event):
                    return False
                return self._move_robot(piper, x, y, z, rx, ry, rz,
                                        0x00, speed, half, stop_event)
        elif mode == 1:
            # XY먼저 → Z
            if not self._move_robot(piper, x, y, cur_z, rx, ry, rz,
                                    0x00, speed, half, stop_event):
                return False
            return self._move_robot(piper, x, y, z, rx, ry, rz,
                                    0x00, speed, half, stop_event)
        else:
            # 동시 이동
            return self._move_robot(piper, x, y, z, rx, ry, rz,
                                    0x00, speed, duration, stop_event)

    # ── 좌표 이동 ────────────────────────────────────────

    def _on_move_to(self):
        if not self.piper:
            return
        if self.worker and self.worker.is_alive():
            self.log("이미 동작 중입니다.")
            return
        x, y, z = [self.coord_spins[i].value() for i in range(3)]
        rx, ry, rz = [self.coord_spins[i].value() for i in range(3, 6)]
        reach = math.sqrt(x**2 + y**2 + z**2)
        spec = ROBOT_SPECS[self.current_robot]
        if spec["use_joint_ctrl"] and reach > spec["max_reach_mm"]:
            self.log(
                f"오류: 목표 거리({reach:.0f}mm) > 최대 도달(~{spec['max_reach_mm']:.0f}mm) — 도달 불가"
            )
            return
        speed = self.transit_speed_spin.value()
        mode_name = self.move_mode_combo.currentText()
        self.log(f"이동: X={x}, Y={y}, Z={z} [{mode_name}]")
        self._set_action_buttons(False)

        def _move(stop_event=None):
            try:
                self._move_sequenced(
                    self.piper, x, y, z, rx, ry, rz, speed, 4.0, stop_event
                )
                self.log("이동 완료")
            except Exception as e:
                self.log(f"이동 오류: {e}")
            finally:
                self.task_done_signal.emit()

        self.worker = RobotWorker(_move)
        self.worker.start()

    # ── Pick Up ──────────────────────────────────────────

    def _on_pick_up(self):
        if not self.piper:
            return
        if self.worker and self.worker.is_alive():
            self.log("이미 동작 중입니다.")
            return

        x, y, z = [self.coord_spins[i].value() for i in range(3)]
        rx, ry, rz = [self.coord_spins[i].value() for i in range(3, 6)]

        reach = math.sqrt(x * x + y * y + z * z)
        spec = ROBOT_SPECS[self.current_robot]
        if reach > spec["max_reach_mm"]:
            self.log(
                f"오류: 목표 거리({reach:.0f}mm) > 최대 도달(~{spec['max_reach_mm']:.0f}mm) — 도달 불가"
            )
            return

        params = {
            "approach_height": self.approach_height_spin.value(),
            "lift_height": self.lift_height_spin.value(),
            "transit_speed": self.transit_speed_spin.value(),
            "approach_speed": self.approach_speed_spin.value(),
            "gripper_open": int(self.gripper_open_spin.value() * 1000),
            "gripper_effort": self.gripper_effort_spin.value(),
        }
        self._set_action_buttons(False)
        self.log(f"[{self.current_robot}] Pick Up: ({x}, {y}, {z})")
        self.status_signal.emit(f"{self.current_robot} 동작 중...", "#2196F3")

        self.worker = RobotWorker(self._pick_up_task, x, y, z, rx, ry, rz, params)
        self.worker.start()

    def _pick_up_task(self, x, y, z, rx, ry, rz, params, stop_event=None):
        piper = self.piper
        approach_z = z + params["approach_height"]
        lift_z = z + params["lift_height"]
        gripper_open = params["gripper_open"]
        effort = params["gripper_effort"]
        t_spd, a_spd = params["transit_speed"], params["approach_speed"]

        def _gripper_wait(angle, eff, sec):
            """그리퍼 명령을 연속 전송하며 대기"""
            end = time.time() + sec
            while time.time() < end:
                if stop_event and stop_event.is_set():
                    return False
                piper.GripperCtrl(angle, eff, 0x01, 0)
                time.sleep(0.005)
            return True

        try:
            self.log("[1/5] 그리퍼 열기")
            if not _gripper_wait(gripper_open, effort, 1.0):
                self.log("정지됨.")
                self.task_done_signal.emit()
                return

            self.log(f"[2/5] 접근 (Z={approach_z:.1f})")
            if not self._move_robot(
                piper, x, y, approach_z, rx, ry, rz, 0x00, t_spd, 3.0, stop_event
            ):
                self.log("정지/IK실패.")
                self.task_done_signal.emit()
                return

            self.log(f"[3/5] 하강 (Z={z:.1f})")
            if not self._move_robot(
                piper, x, y, z, rx, ry, rz, 0x02, a_spd, 3.0, stop_event
            ):
                self.log("정지/IK실패.")
                self.task_done_signal.emit()
                return

            self.log("[4/5] 그리퍼 닫기")
            if not _gripper_wait(0, effort, 1.0):
                self.log("정지됨.")
                self.task_done_signal.emit()
                return

            self.log(f"[5/5] 들어올리기 (Z={lift_z:.1f})")
            if not self._move_robot(
                piper, x, y, lift_z, rx, ry, rz, 0x02, a_spd, 3.0, stop_event
            ):
                self.log("정지/IK실패.")
                self.task_done_signal.emit()
                return

            self.log("Pick Up 완료!")
        except Exception as e:
            self.log(f"오류: {e}")
        finally:
            self.task_done_signal.emit()

    def _set_action_buttons(self, enabled):
        for btn in [self.btn_pick, self.btn_move_to, self.btn_home]:
            btn.setEnabled(enabled)

    def _on_task_done(self):
        self._set_action_buttons(True)
        if self.connected:
            self.status_signal.emit(f"{self.current_robot} 활성 (Enabled)", "#4CAF50")

    # ── 수동 조작 (Jog) ─────────────────────────────────

    def _jog_start(self, dx, dy, dz):
        """버튼 누르는 동안 해당 방향으로 스텝 이동"""
        if not self.piper or not self.connected:
            return
        if self.worker and self.worker.is_alive():
            return
        self._jog_active = True

        step = self.jog_step_spin.value()
        speed = self.jog_speed_spin.value()

        # 첫 조그 시 현재 FK 위치로 초기화, 이후엔 누적 좌표 사용
        if self._jog_target is None:
            try:
                cal_rad = self._read_calibrated_joints_rad()
                fk_pos = MidiKinematics.fk(cal_rad)
                self._jog_target = [fk_pos[0] * 1000, fk_pos[1] * 1000, fk_pos[2] * 1000]
            except Exception:
                return

        self._jog_target[0] += dx * step
        self._jog_target[1] += dy * step
        self._jog_target[2] += dz * step
        target_x, target_y, target_z = self._jog_target

        def _jog_move():
            ok = self._move_robot(self.piper, target_x, target_y, target_z,
                                  0, 85, 0, 0x00, speed, 1.5)
            if not ok:
                # IK 실패 시 이동분 되돌리기
                self._jog_target[0] -= dx * step
                self._jog_target[1] -= dy * step
                self._jog_target[2] -= dz * step
            self._jog_active = False

        threading.Thread(target=_jog_move, daemon=True).start()

    def _jog_stop(self):
        self._jog_active = False

    # ── 정지 ─────────────────────────────────────────────

    def _on_stop(self):
        if not self.piper:
            return
        if self.worker and self.worker.is_alive():
            self.worker.request_stop()
        try:
            self.piper.DisableArm(7)
        except Exception:
            pass
        self.log("긴급 정지! 토크 Disable.")
        self.status_signal.emit(f"{self.current_robot} 연결됨 (Disabled)", "#FF9800")
        self._set_action_buttons(True)

    # ── 종료 ─────────────────────────────────────────────

    # ── 설정 저장/복원 ──────────────────────────────────

    def _save_settings(self):
        s = QSettings("MidiPiper", "PickUpUI")
        s.setValue("robot", self.robot_combo.currentText())
        s.setValue("can_port", self.can_port_input.currentText())
        coord_keys = ["x", "y", "z", "rx", "ry", "rz"]
        for i, key in enumerate(coord_keys):
            s.setValue(f"coord/{key}", self.coord_spins[i].value())
        for i in range(6):
            s.setValue(f"joint_offset/{i}", self.joint_offset_spins[i].value())
        s.setValue("approach_height", self.approach_height_spin.value())
        s.setValue("lift_height", self.lift_height_spin.value())
        s.setValue("transit_speed", self.transit_speed_spin.value())
        s.setValue("approach_speed", self.approach_speed_spin.value())
        s.setValue("gripper_open", self.gripper_open_spin.value())
        s.setValue("gripper_effort", self.gripper_effort_spin.value())
        s.setValue("jog_step", self.jog_step_spin.value())
        s.setValue("jog_speed", self.jog_speed_spin.value())
        s.setValue("move_mode", self.move_mode_combo.currentIndex())

    def _load_settings(self):
        s = QSettings("MidiPiper", "PickUpUI")
        if not s.contains("robot"):
            return
        robot = s.value("robot", "Midi")
        self.robot_combo.setCurrentText(robot)
        self.current_robot = robot
        self._apply_robot_spec()
        self.can_port_input.setCurrentText(s.value("can_port", "can0"))
        coord_keys = ["x", "y", "z", "rx", "ry", "rz"]
        for i, key in enumerate(coord_keys):
            val = s.value(f"coord/{key}", type=float)
            if val is not None:
                self.coord_spins[i].setValue(val)
        for i in range(6):
            val = s.value(f"joint_offset/{i}", type=float)
            if val is not None:
                self.joint_offset_spins[i].setValue(val)
        if s.contains("approach_height"):
            self.approach_height_spin.setValue(s.value("approach_height", type=float))
        if s.contains("lift_height"):
            self.lift_height_spin.setValue(s.value("lift_height", type=float))
        if s.contains("transit_speed"):
            self.transit_speed_spin.setValue(s.value("transit_speed", type=int))
        if s.contains("approach_speed"):
            self.approach_speed_spin.setValue(s.value("approach_speed", type=int))
        if s.contains("gripper_open"):
            self.gripper_open_spin.setValue(s.value("gripper_open", type=float))
        if s.contains("gripper_effort"):
            self.gripper_effort_spin.setValue(s.value("gripper_effort", type=int))
        if s.contains("jog_step"):
            self.jog_step_spin.setValue(s.value("jog_step", type=float))
        if s.contains("jog_speed"):
            self.jog_speed_spin.setValue(s.value("jog_speed", type=int))
        if s.contains("move_mode"):
            self.move_mode_combo.setCurrentIndex(s.value("move_mode", type=int))

    def closeEvent(self, event):
        self._save_settings()
        if self.worker and self.worker.is_alive():
            self.worker.request_stop()
            self.worker.join(timeout=2)
        if self.piper and self.connected:
            try:
                # 초기위치로 이동 후 토크 OFF
                self.log("종료: 초기위치로 이동 중...")
                spec = ROBOT_SPECS[self.current_robot]
                home_deg = spec["home_joints_deg"]
                offsets_deg = self._get_joint_offsets_deg()
                j = [deg_to_unit(home_deg[i] - offsets_deg[i]) for i in range(6)]
                speed = self.transit_speed_spin.value()
                end_time = time.time() + 8.0
                settle_count = 0
                while time.time() < end_time:
                    self.piper.MotionCtrl_2(0x01, 0x01, speed, 0x00)
                    self.piper.JointCtrl(j[0], j[1], j[2], j[3], j[4], j[5])
                    try:
                        js = self.piper.GetArmJointMsgs().joint_state
                        cur = [js.joint_1, js.joint_2, js.joint_3,
                               js.joint_4, js.joint_5, js.joint_6]
                        if max(abs(cur[i] - j[i]) for i in range(6)) < 300:
                            settle_count += 1
                            if settle_count >= 20:
                                break
                        else:
                            settle_count = 0
                    except Exception:
                        pass
                    time.sleep(0.005)
                self.piper.DisableArm(7)
                time.sleep(0.3)
                self.piper.DisconnectPort()
            except Exception:
                try:
                    self.piper.DisableArm(7)
                    self.piper.DisconnectPort()
                except Exception:
                    pass
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = PiperPickUpUI()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
