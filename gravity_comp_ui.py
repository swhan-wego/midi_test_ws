#!/usr/bin/env python3
"""Midi / Piper 중력 보상 운동 테스트 GUI (PyQt5)

로봇 타입에 따라 다른 방식으로 중력 보상을 구현합니다:

  Midi  — 고속 위치 추종 (Fast Position Following)
          현재 관절 위치를 읽어 즉시 그 위치로 JointCtrl 명령 재전송.
          위치 오차 ≈ 0 → 보정 토크 ≈ 0 → 손으로 밀면 새 위치에서 홀드.
          펌웨어 내부 중력 보상이 자체 무게를 지지.

  Piper — MIT 모드 (kp=0, kd=댐핑)
          JointMitCtrl로 위치 강성 없이 댐핑만 적용.

사용 방법:
  1. 로봇 타입(Midi/Piper)과 CAN 포트를 선택 후 [연결]
  2. [중력 보상 활성화] → 로봇을 손으로 자유롭게 움직임
  3. 원하는 자세에서 [현재 위치 저장] → 웨이포인트 추가
  4. [중력 보상 비활성화] 후 [웨이포인트 재생]
"""

import sys
import os
import math
import time
import json
import threading
from typing import List, Optional

import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QGroupBox, QLabel, QDoubleSpinBox, QSpinBox,
    QPushButton, QTextEdit, QComboBox, QSplitter,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QCheckBox, QProgressBar, QScrollArea,
    QFileDialog, QMessageBox, QAbstractItemView,
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QSettings
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWidgets import QSizePolicy

from piper_sdk import C_PiperInterface

# ── 단위 변환 ────────────────────────────────────────────

def raw_to_deg(raw: int) -> float:
    """SDK raw 값(0.001°) → 도(°)"""
    return raw / 1000.0

def deg_to_raw(deg: float) -> int:
    """도(°) → SDK raw 값(0.001°)"""
    return int(deg * 1000)

def deg_to_rad(deg: float) -> float:
    return math.radians(deg)

def rad_to_deg(rad: float) -> float:
    return math.degrees(rad)

# ── 로봇별 설정 ──────────────────────────────────────────

ROBOT_SPECS = {
    "Midi": {
        "joint_limits_deg": [
            (-135.3, 135.3),
            (0.0, 150.1),
            (-210.3, 0.0),
            (-90.0, 90.0),
            (-180.0, 0.0),
            (-90.0, 90.0),
        ],
        "home_joints_deg": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        # Midi: MIT 모드 미지원 → 대기 모드(ctrl_mode=0x00)로 위치 제어기 해제
        "gc_mode": "standby",
    },
    "Piper": {
        "joint_limits_deg": [
            (-150.0, 150.0),
            (0.0, 180.0),
            (-170.0, 0.0),
            (-100.0, 100.0),
            (-70.0, 70.0),
            (-120.0, 120.0),
        ],
        "home_joints_deg": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        # Piper: MIT 모드 지원
        "gc_mode": "mit",
        "kd_default": 0.8,
        "kd_range": (0.0, 5.0),
    },
}

# ── 워커 스레드 ──────────────────────────────────────────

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


# ── 메인 UI ──────────────────────────────────────────────

class GravityCompUI(QMainWindow):
    log_signal = pyqtSignal(str)
    status_signal = pyqtSignal(str, str)   # (text, color)
    joints_signal = pyqtSignal(list)       # [deg × 6]
    task_done_signal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.piper: Optional[C_PiperInterface] = None
        self.connected = False
        self.gravity_comp_active = False
        self._gc_thread: Optional[threading.Thread] = None
        self._gc_stop = threading.Event()
        self._worker: Optional[WorkerThread] = None
        self._current_joints_deg = [0.0] * 6  # 최신 관절 각도

        self.log_signal.connect(self._append_log)
        self.status_signal.connect(self._set_status)
        self.joints_signal.connect(self._update_joint_display)
        self.task_done_signal.connect(self._on_task_done)

        self._init_ui()
        self._load_settings()
        self._start_feedback_timer()

    # ── UI 구성 ──────────────────────────────────────────

    def _init_ui(self):
        self.setWindowTitle("중력 보상 운동 테스트")
        self.setMinimumSize(1100, 750)
        self.resize(1250, 850)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        # 상태 표시
        self.status_label = QLabel("● 미연결")
        self.status_label.setStyleSheet(
            "color: gray; font-weight: bold; font-size: 14px; padding: 2px;"
        )
        root.addWidget(self.status_label)

        # 가로 스플리터
        hsplit = QSplitter(Qt.Horizontal)
        root.addWidget(hsplit)

        # ── 왼쪽 패널 ──
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_w = QWidget()
        left_layout = QVBoxLayout(left_w)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        left_layout.addWidget(self._build_connection_group())
        left_layout.addWidget(self._build_gravity_comp_group())
        left_layout.addWidget(self._build_playback_group())
        left_layout.addStretch()

        left_scroll.setWidget(left_w)
        left_scroll.setMinimumWidth(260)
        left_scroll.setMaximumWidth(340)
        hsplit.addWidget(left_scroll)

        # ── 오른쪽 패널 ──
        right_w = QWidget()
        right_layout = QVBoxLayout(right_w)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)

        right_layout.addWidget(self._build_joint_monitor_group())
        right_layout.addWidget(self._build_waypoint_group())

        log_group = QGroupBox("로그")
        log_layout = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(140)
        self.log_text.setFont(QFont("Monospace", 9))
        log_layout.addWidget(self.log_text)
        right_layout.addWidget(log_group)

        hsplit.addWidget(right_w)
        hsplit.setStretchFactor(0, 0)
        hsplit.setStretchFactor(1, 1)

    def _build_connection_group(self):
        g = QGroupBox("연결")
        grid = QGridLayout(g)

        grid.addWidget(QLabel("로봇:"), 0, 0)
        self.robot_combo = QComboBox()
        self.robot_combo.addItems(["Midi", "Piper"])
        self.robot_combo.currentTextChanged.connect(self._on_robot_changed)
        grid.addWidget(self.robot_combo, 0, 1)

        grid.addWidget(QLabel("CAN:"), 1, 0)
        self.can_combo = QComboBox()
        self.can_combo.setEditable(True)
        self.can_combo.addItems(["can0", "can1"])
        grid.addWidget(self.can_combo, 1, 1)

        self.btn_connect = QPushButton("연결")
        self.btn_connect.clicked.connect(self._on_connect)
        self.btn_connect.setStyleSheet("font-weight: bold; padding: 6px;")
        grid.addWidget(self.btn_connect, 2, 0)

        self.btn_disconnect = QPushButton("연결 해제")
        self.btn_disconnect.clicked.connect(self._on_disconnect)
        self.btn_disconnect.setEnabled(False)
        self.btn_disconnect.setStyleSheet("padding: 6px;")
        grid.addWidget(self.btn_disconnect, 2, 1)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_gravity_comp_group(self):
        g = QGroupBox("중력 보상 제어")
        layout = QVBoxLayout(g)

        # Piper 전용: MIT 댐핑(kd)
        self.kd_row_widget = QWidget()
        kd_row = QHBoxLayout(self.kd_row_widget)
        kd_row.setContentsMargins(0, 0, 0, 0)
        kd_row.addWidget(QLabel("댐핑(kd):"))
        self.kd_spin = QDoubleSpinBox()
        self.kd_spin.setDecimals(2)
        self.kd_spin.setSingleStep(0.05)
        self.kd_spin.setRange(0.0, 5.0)
        self.kd_spin.setValue(0.8)
        self.kd_spin.setToolTip(
            "MIT 댐핑 계수 (kd) — Piper 전용\n"
            "0: 저항 없음 (자유 낙하 위험)\n"
            "0.3~0.8: 부드러운 저항\n"
            "1.0 이상: 강한 저항"
        )
        kd_row.addWidget(self.kd_spin)
        layout.addWidget(self.kd_row_widget)

        # Midi 전용: 방식 안내 레이블
        self.midi_info_widget = QLabel(
            "Midi: 대기 모드(ctrl_mode=0x00)\n"
            "위치 제어기를 해제하여 손으로\n"
            "자유롭게 이동 가능합니다."
        )
        self.midi_info_widget.setStyleSheet(
            "color: #2980b9; font-size: 10px; "
            "border: 1px solid #aed6f1; border-radius: 4px; padding: 4px;"
        )
        self.midi_info_widget.setWordWrap(True)
        layout.addWidget(self.midi_info_widget)

        # 활성화/비활성화 버튼
        self.btn_gc_on = QPushButton("중력 보상 활성화")
        self.btn_gc_on.setStyleSheet(
            "font-weight: bold; padding: 10px; background-color: #2ecc71; color: white;"
        )
        self.btn_gc_on.clicked.connect(self._on_gc_enable)
        self.btn_gc_on.setEnabled(False)
        layout.addWidget(self.btn_gc_on)

        self.btn_gc_off = QPushButton("중력 보상 비활성화")
        self.btn_gc_off.setStyleSheet(
            "font-weight: bold; padding: 10px; background-color: #e74c3c; color: white;"
        )
        self.btn_gc_off.clicked.connect(self._on_gc_disable)
        self.btn_gc_off.setEnabled(False)
        layout.addWidget(self.btn_gc_off)

        # 중력 보상 상태 표시
        self.gc_status_label = QLabel("● 비활성")
        self.gc_status_label.setStyleSheet("color: gray; font-weight: bold; font-size: 12px;")
        self.gc_status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.gc_status_label)

        # 설명
        info = QLabel(
            "활성화 시 로봇 팔을 손으로\n"
            "자유롭게 움직일 수 있습니다.\n"
            "원하는 자세에서 '저장' 버튼을\n"
            "눌러 웨이포인트를 기록하세요."
        )
        info.setStyleSheet("color: #555; font-size: 10px;")
        info.setWordWrap(True)
        layout.addWidget(info)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_playback_group(self):
        g = QGroupBox("웨이포인트 재생")
        layout = QVBoxLayout(g)

        spd_row = QHBoxLayout()
        spd_row.addWidget(QLabel("속도(%):"))
        self.spd_spin = QSpinBox()
        self.spd_spin.setRange(1, 100)
        self.spd_spin.setValue(30)
        spd_row.addWidget(self.spd_spin)
        layout.addLayout(spd_row)

        self.loop_check = QCheckBox("반복 재생")
        layout.addWidget(self.loop_check)

        self.btn_play = QPushButton("재생 시작")
        self.btn_play.setStyleSheet(
            "font-weight: bold; padding: 8px; background-color: #3498db; color: white;"
        )
        self.btn_play.clicked.connect(self._on_play)
        self.btn_play.setEnabled(False)
        layout.addWidget(self.btn_play)

        self.btn_stop_play = QPushButton("재생 중지")
        self.btn_stop_play.setStyleSheet("padding: 8px;")
        self.btn_stop_play.clicked.connect(self._on_stop_play)
        self.btn_stop_play.setEnabled(False)
        layout.addWidget(self.btn_stop_play)

        # 홈 이동
        self.btn_home = QPushButton("홈 위치로 이동")
        self.btn_home.setStyleSheet("padding: 8px;")
        self.btn_home.clicked.connect(self._on_go_home)
        self.btn_home.setEnabled(False)
        layout.addWidget(self.btn_home)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_joint_monitor_group(self):
        g = QGroupBox("관절 상태 실시간 모니터")
        grid = QGridLayout(g)
        grid.setSpacing(4)

        headers = ["관절", "각도 (°)", "범위", ""]
        for col, h in enumerate(headers):
            lbl = QLabel(h)
            lbl.setStyleSheet("font-weight: bold;")
            grid.addWidget(lbl, 0, col)

        self._joint_labels = []
        self._joint_bars = []
        self._joint_limit_labels = []

        for i in range(6):
            row = i + 1
            name_lbl = QLabel(f"J{i+1}")
            name_lbl.setStyleSheet("font-weight: bold; min-width: 30px;")
            grid.addWidget(name_lbl, row, 0)

            val_lbl = QLabel("  0.000°")
            val_lbl.setStyleSheet("font-family: monospace; min-width: 80px;")
            val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(val_lbl, row, 1)
            self._joint_labels.append(val_lbl)

            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(500)
            bar.setTextVisible(False)
            bar.setFixedHeight(18)
            bar.setStyleSheet(
                "QProgressBar { border: 1px solid #aaa; background: #eee; }"
                "QProgressBar::chunk { background: #3498db; }"
            )
            grid.addWidget(bar, row, 2)
            self._joint_bars.append(bar)

            lim_lbl = QLabel("")
            lim_lbl.setStyleSheet("color: #888; font-size: 10px; min-width: 100px;")
            grid.addWidget(lim_lbl, row, 3)
            self._joint_limit_labels.append(lim_lbl)

        g.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        return g

    def _build_waypoint_group(self):
        g = QGroupBox("웨이포인트 목록")
        layout = QVBoxLayout(g)

        # 버튼 행
        btn_row = QHBoxLayout()
        self.btn_save_wp = QPushButton("현재 위치 저장")
        self.btn_save_wp.setStyleSheet(
            "font-weight: bold; padding: 8px; background-color: #9b59b6; color: white;"
        )
        self.btn_save_wp.clicked.connect(self._on_save_waypoint)
        self.btn_save_wp.setEnabled(False)
        btn_row.addWidget(self.btn_save_wp)

        self.btn_del_wp = QPushButton("선택 삭제")
        self.btn_del_wp.clicked.connect(self._on_delete_waypoint)
        btn_row.addWidget(self.btn_del_wp)

        self.btn_clear_wp = QPushButton("전체 삭제")
        self.btn_clear_wp.clicked.connect(self._on_clear_waypoints)
        btn_row.addWidget(self.btn_clear_wp)

        self.btn_move_to_wp = QPushButton("선택 위치로 이동")
        self.btn_move_to_wp.setStyleSheet("padding: 8px;")
        self.btn_move_to_wp.clicked.connect(self._on_move_to_waypoint)
        self.btn_move_to_wp.setEnabled(False)
        btn_row.addWidget(self.btn_move_to_wp)
        layout.addLayout(btn_row)

        # 테이블
        self.wp_table = QTableWidget(0, 8)
        self.wp_table.setHorizontalHeaderLabels(["#", "J1(°)", "J2(°)", "J3(°)", "J4(°)", "J5(°)", "J6(°)", "메모"])
        self.wp_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.wp_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.wp_table.setEditTriggers(QAbstractItemView.DoubleClicked)
        self.wp_table.setMinimumHeight(160)
        layout.addWidget(self.wp_table)

        # 파일 저장/불러오기
        file_row = QHBoxLayout()
        self.btn_file_save = QPushButton("파일 저장")
        self.btn_file_save.clicked.connect(self._on_file_save)
        file_row.addWidget(self.btn_file_save)

        self.btn_file_load = QPushButton("파일 불러오기")
        self.btn_file_load.clicked.connect(self._on_file_load)
        file_row.addWidget(self.btn_file_load)
        layout.addLayout(file_row)

        return g

    # ── 관절 모니터 업데이트 ─────────────────────────────

    def _update_joint_limits_display(self):
        spec = ROBOT_SPECS.get(self.robot_combo.currentText(), ROBOT_SPECS["Midi"])
        limits = spec["joint_limits_deg"]
        for i, (lo, hi) in enumerate(limits):
            self._joint_limit_labels[i].setText(f"[{lo:.0f}° ~ {hi:.0f}°]")

    def _update_joint_display(self, joints_deg: list):
        """관절 각도 표시 업데이트 (메인 스레드에서 호출)"""
        self._current_joints_deg = joints_deg[:]
        spec = ROBOT_SPECS.get(self.robot_combo.currentText(), ROBOT_SPECS["Midi"])
        limits = spec["joint_limits_deg"]

        for i, deg in enumerate(joints_deg):
            self._joint_labels[i].setText(f"{deg:8.3f}°")
            lo, hi = limits[i]
            # 바 위치: [lo, hi] → [0, 1000]
            if hi > lo:
                frac = (deg - lo) / (hi - lo)
            else:
                frac = 0.5
            bar_val = int(max(0, min(1000, frac * 1000)))
            self._joint_bars[i].setValue(bar_val)

            # 한계에 가까우면 빨간색
            margin = 0.1 * (hi - lo)
            if deg <= lo + margin or deg >= hi - margin:
                self._joint_bars[i].setStyleSheet(
                    "QProgressBar { border: 1px solid #aaa; background: #eee; }"
                    "QProgressBar::chunk { background: #e74c3c; }"
                )
            else:
                self._joint_bars[i].setStyleSheet(
                    "QProgressBar { border: 1px solid #aaa; background: #eee; }"
                    "QProgressBar::chunk { background: #3498db; }"
                )

    # ── 피드백 타이머 ────────────────────────────────────

    def _start_feedback_timer(self):
        self._fb_timer = QTimer()
        self._fb_timer.setInterval(100)  # 10Hz
        self._fb_timer.timeout.connect(self._feedback_tick)
        self._fb_timer.start()

    def _feedback_tick(self):
        if not self.connected or self.piper is None:
            return
        try:
            js = self.piper.GetArmJointMsgs().joint_state
            raw = [js.joint_1, js.joint_2, js.joint_3,
                   js.joint_4, js.joint_5, js.joint_6]
            joints_deg = [raw_to_deg(r) for r in raw]
            self.joints_signal.emit(joints_deg)
        except Exception:
            pass

    # ── 연결 ────────────────────────────────────────────

    def _on_robot_changed(self, robot_name: str):
        spec = ROBOT_SPECS.get(robot_name, ROBOT_SPECS["Midi"])
        is_midi = (spec.get("gc_mode") == "standby")

        # Midi: 안내 문구 표시 / Piper: MIT kd 표시
        self.kd_row_widget.setVisible(not is_midi)
        self.midi_info_widget.setVisible(is_midi)

        if not is_midi:
            kd_lo, kd_hi = spec["kd_range"]
            self.kd_spin.setRange(kd_lo, kd_hi)
            self.kd_spin.setValue(spec["kd_default"])

        self._update_joint_limits_display()

    def _on_connect(self):
        can_port = self.can_combo.currentText().strip() or "can0"
        self.log(f"연결 시도: {can_port}")
        self.btn_connect.setEnabled(False)

        def _connect(stop_event):
            try:
                piper = C_PiperInterface(can_name=can_port)
                piper.ConnectPort()
                # Enable 대기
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
                    self.log_signal.emit("Enable 시간 초과. 연결 실패.")
                    self.task_done_signal.emit()
                    return

                self.piper = piper
                self.connected = True
                self.log_signal.emit(f"연결 완료: {can_port}")
                self.status_signal.emit("● 연결됨", "#27ae60")
                self.task_done_signal.emit()
            except Exception as e:
                self.log_signal.emit(f"연결 오류: {e}")
                self.status_signal.emit("● 연결 오류", "#e74c3c")
                self.task_done_signal.emit()

        self._worker = WorkerThread(_connect)
        self._worker.start()

    def _on_task_done(self):
        self.btn_connect.setEnabled(not self.connected)
        self.btn_disconnect.setEnabled(self.connected)
        self.btn_gc_on.setEnabled(self.connected and not self.gravity_comp_active)
        self.btn_gc_off.setEnabled(self.gravity_comp_active)
        self.btn_save_wp.setEnabled(self.connected)
        self.btn_move_to_wp.setEnabled(self.connected and not self.gravity_comp_active)
        self.btn_play.setEnabled(
            self.connected and not self.gravity_comp_active and self.wp_table.rowCount() > 0
        )
        self.btn_stop_play.setEnabled(self._worker is not None and self._worker.is_alive())
        self.btn_home.setEnabled(self.connected and not self.gravity_comp_active)

    def _on_disconnect(self):
        self._stop_gravity_comp()
        if self._worker and self._worker.is_alive():
            self._worker.request_stop()
        if self.piper:
            try:
                self.piper.DisableArm(7)
            except Exception:
                pass
            self.piper = None
        self.connected = False
        self.log("연결 해제됨.")
        self.status_signal.emit("● 미연결", "gray")
        self._on_task_done()

    # ── 중력 보상 모드 ───────────────────────────────────

    def _on_gc_enable(self):
        if not self.connected or self.piper is None:
            return
        if self.gravity_comp_active:
            return
        self.gravity_comp_active = True
        self.gc_status_label.setText("● 활성 - 손으로 움직이세요")
        self.gc_status_label.setStyleSheet("color: #27ae60; font-weight: bold; font-size: 12px;")
        spec = ROBOT_SPECS.get(self.robot_combo.currentText(), ROBOT_SPECS["Midi"])
        if spec.get("gc_mode") == "standby":
            self.log("중력 보상 활성화: 대기 모드 (위치 제어기 해제)")
        else:
            self.log(f"중력 보상 활성화: MIT 모드 (kp=0, kd={self.kd_spin.value():.2f})")
        self._gc_stop.clear()
        self._gc_thread = threading.Thread(target=self._gravity_comp_loop, daemon=True)
        self._gc_thread.start()
        self._on_task_done()

    def _on_gc_disable(self):
        self._stop_gravity_comp()
        self._on_task_done()

    def _stop_gravity_comp(self):
        if not self.gravity_comp_active:
            return
        self._gc_stop.set()
        if self._gc_thread and self._gc_thread.is_alive():
            self._gc_thread.join(timeout=2.0)
        self.gravity_comp_active = False
        self.gc_status_label.setText("● 비활성")
        self.gc_status_label.setStyleSheet("color: gray; font-weight: bold; font-size: 12px;")
        self.log("중력 보상 비활성화: 위치 제어 모드로 복귀")
        # 위치 제어 모드로 복귀
        if self.piper:
            try:
                self.piper.MotionCtrl_2(0x01, 0x01, 50, 0x00)
            except Exception:
                pass

    def _gravity_comp_loop(self):
        """로봇 타입에 따라 적합한 중력 보상 루프 실행"""
        spec = ROBOT_SPECS.get(self.robot_combo.currentText(), ROBOT_SPECS["Midi"])
        if spec.get("gc_mode") == "standby":
            self._gc_loop_standby()
        else:
            self._gc_loop_mit()

    def _gc_loop_standby(self):
        """Midi 전용: 대기 모드(ctrl_mode=0x00)로 위치 제어기 해제

        MotionCtrl_2(0x00) → 위치 제어기 비활성화.
        모터는 enable 상태 유지 → 팔이 낙하하지 않고 손으로 자유롭게 이동 가능.
        비활성화 시 현재 위치를 읽어 JointCtrl로 홀드.
        """
        piper = self.piper
        if piper is None:
            return
        try:
            # 대기 모드: 위치 제어기 해제
            piper.MotionCtrl_2(0x00, 0x01, 50, 0x00)
            time.sleep(0.05)

            # 대기 모드 유지 (계속 전송하지 않으면 일부 펌웨어가 복귀할 수 있음)
            while not self._gc_stop.is_set():
                try:
                    piper.MotionCtrl_2(0x00, 0x01, 50, 0x00)
                except Exception:
                    pass
                time.sleep(0.1)  # 10Hz 유지 전송으로 충분

        except Exception as e:
            self.log_signal.emit(f"중력 보상 오류: {e}")
        finally:
            # 비활성화 시: 현재 위치 읽어 그 자리에서 홀드
            try:
                js = piper.GetArmJointMsgs().joint_state
                hold = [js.joint_1, js.joint_2, js.joint_3,
                        js.joint_4, js.joint_5, js.joint_6]
                piper.MotionCtrl_2(0x01, 0x01, 50, 0x00)
                time.sleep(0.05)
                # 현재 위치를 목표로 설정 → 그 자리에서 홀드
                deadline = time.time() + 1.0
                while time.time() < deadline:
                    piper.MotionCtrl_2(0x01, 0x01, 50, 0x00)
                    piper.JointCtrl(*hold)
                    time.sleep(0.01)
            except Exception:
                pass

    def _gc_loop_mit(self):
        """Piper 전용: MIT 모드 (kp=0, kd=댐핑)

        JointMitCtrl로 위치 강성 없이 댐핑만 적용.
        """
        piper = self.piper
        if piper is None:
            return
        try:
            # MIT 모드 진입 (MOVE M + MIT)
            piper.MotionCtrl_2(0x01, 0x04, 50, 0xAD)
            time.sleep(0.1)

            while not self._gc_stop.is_set():
                kd = self.kd_spin.value()

                try:
                    js = piper.GetArmJointMsgs().joint_state
                    raw = [js.joint_1, js.joint_2, js.joint_3,
                           js.joint_4, js.joint_5, js.joint_6]
                    joints_rad = [deg_to_rad(raw_to_deg(r)) for r in raw]
                except Exception:
                    time.sleep(0.01)
                    continue

                # kp=0: 위치 강성 없음, kd: 댐핑만 적용
                for motor_num, pos_rad in enumerate(joints_rad, start=1):
                    try:
                        piper.JointMitCtrl(
                            motor_num=motor_num,
                            pos_ref=pos_rad,
                            vel_ref=0.0,
                            kp=0.0,
                            kd=kd,
                            t_ref=0.0,
                        )
                    except Exception:
                        pass

                time.sleep(0.01)  # 100Hz

        except Exception as e:
            self.log_signal.emit(f"중력 보상 오류: {e}")
        finally:
            try:
                piper.MotionCtrl_2(0x01, 0x01, 50, 0x00)
            except Exception:
                pass

    # ── 웨이포인트 관리 ──────────────────────────────────

    def _on_save_waypoint(self):
        joints = self._current_joints_deg[:]
        row = self.wp_table.rowCount()
        self.wp_table.insertRow(row)
        self.wp_table.setItem(row, 0, QTableWidgetItem(str(row + 1)))
        for col, val in enumerate(joints):
            item = QTableWidgetItem(f"{val:.2f}")
            item.setTextAlignment(Qt.AlignCenter)
            self.wp_table.setItem(row, col + 1, item)
        self.wp_table.setItem(row, 7, QTableWidgetItem(f"WP{row+1}"))
        self.log(f"웨이포인트 {row+1} 저장: {[f'{j:.1f}°' for j in joints]}")
        self._on_task_done()

    def _on_delete_waypoint(self):
        rows = sorted(
            set(idx.row() for idx in self.wp_table.selectedIndexes()),
            reverse=True,
        )
        for row in rows:
            self.wp_table.removeRow(row)
        self._renumber_waypoints()
        self._on_task_done()

    def _on_clear_waypoints(self):
        if self.wp_table.rowCount() == 0:
            return
        if QMessageBox.question(self, "확인", "모든 웨이포인트를 삭제할까요?",
                                QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
            self.wp_table.setRowCount(0)
            self._on_task_done()

    def _renumber_waypoints(self):
        for row in range(self.wp_table.rowCount()):
            self.wp_table.setItem(row, 0, QTableWidgetItem(str(row + 1)))

    def _get_waypoint(self, row: int) -> Optional[List[float]]:
        try:
            return [float(self.wp_table.item(row, col + 1).text()) for col in range(6)]
        except Exception:
            return None

    def _on_move_to_waypoint(self):
        rows = list(set(idx.row() for idx in self.wp_table.selectedIndexes()))
        if not rows:
            self.log("이동할 웨이포인트를 선택하세요.")
            return
        row = rows[0]
        joints_deg = self._get_waypoint(row)
        if joints_deg is None:
            return
        self._start_joint_move(joints_deg, speed=self.spd_spin.value())

    def _on_play(self):
        if not self.connected or self.piper is None:
            return
        if self.wp_table.rowCount() == 0:
            self.log("재생할 웨이포인트가 없습니다.")
            return
        if self.gravity_comp_active:
            self.log("중력 보상 모드 해제 후 재생하세요.")
            return

        waypoints = []
        for row in range(self.wp_table.rowCount()):
            wp = self._get_waypoint(row)
            if wp:
                waypoints.append(wp)

        speed = self.spd_spin.value()
        loop = self.loop_check.isChecked()

        def _play(stop_event):
            self.log_signal.emit(f"재생 시작 ({len(waypoints)}개 웨이포인트, 속도 {speed}%)")
            iteration = 0
            while not stop_event.is_set():
                iteration += 1
                for i, wp in enumerate(waypoints):
                    if stop_event.is_set():
                        break
                    self.log_signal.emit(f"  → WP{i+1}: {[f'{j:.1f}°' for j in wp]}")
                    self._move_joints_blocking(wp, speed, stop_event)
                    if stop_event.is_set():
                        break
                    time.sleep(0.3)
                if not loop or stop_event.is_set():
                    break
            self.log_signal.emit("재생 완료")
            self.task_done_signal.emit()

        self._worker = WorkerThread(_play)
        self._worker.start()
        self.btn_stop_play.setEnabled(True)
        self.btn_play.setEnabled(False)

    def _on_stop_play(self):
        if self._worker and self._worker.is_alive():
            self._worker.request_stop()
            self.log("재생 중지 요청됨")
        self._on_task_done()

    def _on_go_home(self):
        spec = ROBOT_SPECS.get(self.robot_combo.currentText(), ROBOT_SPECS["Midi"])
        home = spec["home_joints_deg"]
        self._start_joint_move(home, speed=self.spd_spin.value())

    def _start_joint_move(self, joints_deg: List[float], speed: int):
        if not self.connected or self.piper is None:
            return
        if self.gravity_comp_active:
            self.log("중력 보상 모드 해제 후 이동하세요.")
            return

        def _move(stop_event):
            self._move_joints_blocking(joints_deg, speed, stop_event)
            self.log_signal.emit("이동 완료")
            self.task_done_signal.emit()

        self._worker = WorkerThread(_move)
        self._worker.start()

    def _move_joints_blocking(self, joints_deg: List[float],
                               speed: int, stop_event: threading.Event):
        """위치 제어 모드로 지정 관절 각도로 이동 (블로킹)"""
        piper = self.piper
        if piper is None:
            return
        raw = [deg_to_raw(d) for d in joints_deg]
        piper.MotionCtrl_2(0x01, 0x01, speed, 0x00)
        deadline = time.time() + 15.0
        settle = 0
        while time.time() < deadline and not stop_event.is_set():
            piper.MotionCtrl_2(0x01, 0x01, speed, 0x00)
            piper.JointCtrl(*raw)
            try:
                js = piper.GetArmJointMsgs().joint_state
                cur = [js.joint_1, js.joint_2, js.joint_3,
                       js.joint_4, js.joint_5, js.joint_6]
                max_err = max(abs(cur[i] - raw[i]) for i in range(6))
                if max_err < 500:    # 0.5° 이내
                    settle += 1
                    if settle >= 15:
                        break
                else:
                    settle = 0
            except Exception:
                pass
            time.sleep(0.01)

    # ── 파일 저장/불러오기 ───────────────────────────────

    def _on_file_save(self):
        if self.wp_table.rowCount() == 0:
            self.log("저장할 웨이포인트가 없습니다.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "웨이포인트 저장", "waypoints.json", "JSON (*.json)"
        )
        if not path:
            return
        data = {"robot": self.robot_combo.currentText(), "waypoints": []}
        for row in range(self.wp_table.rowCount()):
            wp = self._get_waypoint(row)
            memo_item = self.wp_table.item(row, 7)
            memo = memo_item.text() if memo_item else ""
            if wp:
                data["waypoints"].append({"joints_deg": wp, "memo": memo})
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        self.log(f"저장: {path} ({len(data['waypoints'])}개 웨이포인트)")

    def _on_file_load(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "웨이포인트 불러오기", "", "JSON (*.json)"
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            robot = data.get("robot", "Midi")
            idx = self.robot_combo.findText(robot)
            if idx >= 0:
                self.robot_combo.setCurrentIndex(idx)
            self.wp_table.setRowCount(0)
            for i, entry in enumerate(data.get("waypoints", [])):
                joints = entry.get("joints_deg", [0.0] * 6)
                memo = entry.get("memo", f"WP{i+1}")
                row = self.wp_table.rowCount()
                self.wp_table.insertRow(row)
                self.wp_table.setItem(row, 0, QTableWidgetItem(str(row + 1)))
                for col, val in enumerate(joints):
                    item = QTableWidgetItem(f"{val:.2f}")
                    item.setTextAlignment(Qt.AlignCenter)
                    self.wp_table.setItem(row, col + 1, item)
                self.wp_table.setItem(row, 7, QTableWidgetItem(memo))
            self.log(f"불러오기: {path} ({self.wp_table.rowCount()}개 웨이포인트)")
            self._on_task_done()
        except Exception as e:
            QMessageBox.critical(self, "오류", f"파일 불러오기 실패:\n{e}")

    # ── 설정 저장/불러오기 ───────────────────────────────

    def _save_settings(self):
        s = QSettings("GravityComp", "GravityCompUI")
        s.setValue("robot", self.robot_combo.currentText())
        s.setValue("can_port", self.can_combo.currentText())
        s.setValue("kd", self.kd_spin.value())
        s.setValue("speed", self.spd_spin.value())
        s.setValue("loop", self.loop_check.isChecked())

    def _load_settings(self):
        s = QSettings("GravityComp", "GravityCompUI")
        robot = s.value("robot", "Midi")
        idx = self.robot_combo.findText(robot)
        if idx >= 0:
            self.robot_combo.setCurrentIndex(idx)
        can_port = s.value("can_port", "can0")
        idx = self.can_combo.findText(can_port)
        if idx >= 0:
            self.can_combo.setCurrentIndex(idx)
        else:
            self.can_combo.setCurrentText(can_port)
        try:
            self.kd_spin.setValue(float(s.value("kd", 0.8)))
            self.spd_spin.setValue(int(s.value("speed", 30)))
        except Exception:
            pass
        self.loop_check.setChecked(s.value("loop", False) == "true" or s.value("loop", False) is True)
        # 로봇 타입에 따라 파라미터 UI 토글 초기화
        self._on_robot_changed(self.robot_combo.currentText())

    # ── 로그 ────────────────────────────────────────────

    def log(self, msg: str):
        self.log_signal.emit(msg)

    def _append_log(self, msg: str):
        from datetime import datetime
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{ts}] {msg}")
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )

    def _set_status(self, text: str, color: str):
        self.status_label.setText(text)
        self.status_label.setStyleSheet(
            f"color: {color}; font-weight: bold; font-size: 14px; padding: 2px;"
        )

    # ── 종료 ────────────────────────────────────────────

    def closeEvent(self, event):
        self._save_settings()
        self._stop_gravity_comp()
        if self._worker and self._worker.is_alive():
            self._worker.request_stop()
        if self.piper and self.connected:
            try:
                self.piper.DisableArm(7)
            except Exception:
                pass
        event.accept()


# ── 진입점 ───────────────────────────────────────────────

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = GravityCompUI()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
