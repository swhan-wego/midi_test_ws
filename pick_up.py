#!/usr/bin/env python3
"""Piper SDK를 사용하여 특정 좌표의 물건을 집어 올리는 스크립트

Midi: JointCtrl + 수치 IK (Midi 펌웨어가 EndPoseCtrl 미지원)
Piper: EndPoseCtrl (카테시안)
"""

import time
import math
import numpy as np
from scipy.optimize import minimize
from piper_sdk import C_PiperInterface

# ============ 설정값 ============
CAN_PORT = "can0"
ROBOT_TYPE = "Midi"  # "Midi" 또는 "Piper"

# 물건 위치 (mm 단위)
TARGET_X = 50.0
TARGET_Y = 0.0
TARGET_Z = 150.0

# 엔드이펙터 자세 (degree, Piper EndPoseCtrl용)
TARGET_RX = 0.0
TARGET_RY = 85.0
TARGET_RZ = 0.0

# 접근/퇴피 높이 오프셋 (mm)
APPROACH_HEIGHT = 60.0
LIFT_HEIGHT = 80.0

# 그리퍼 설정
GRIPPER_OPEN = 25000    # 0.001mm 단위
GRIPPER_CLOSE = 0
GRIPPER_EFFORT = 800

# 이동 속도 (%)
TRANSIT_SPEED = 50
APPROACH_SPEED = 30
# ==================================

# ── 변환 ─────────────────────────

def mm_to_unit(mm): return int(mm * 1000)
def deg_to_unit(deg): return int(deg * 1000)
def rad_to_joint_unit(rad): return round(rad * 57295.7795)

# ── 행렬 유틸 ────────────────────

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

# ── Midi 기구학 ──────────────────

class MidiKinematics:
    # xacro 기반 - 수정본이 올바름
    JOINTS = [
        ((0, 0, 0.05), (0, 0, 0), -1),
        ((0, 0, 0.0235), (-1.5708, 0, 0), +1),
        ((-0.093969, -0.034202, 0), (0, 0, 0), +1),       # J3: xacro axis +1
        ((0.048137, -0.067619, -0.0055), (1.5708, 0, 0.61087), +1),
        ((-0.00046798, 0, 0.042485), (-1.5708, -0.61087, 0), +1),  # J5: xacro axis +1
        ((0.059991, 0.042458, 1.7436e-05), (1.5708, -0.012784, 2.1817), +1),
    ]
    TCP_OFFSET = (0, 0, 0.11)
    JOINT_LIMITS = [
        (-2.36, 2.36), (0.0, 2.62), (-3.67, 0.0),
        (-1.57, 1.57), (-3.14, 0.0), (-1.57, 1.57),
    ]
    MAX_REACH_M = 0.28
    MIN_REACH_M = 0.03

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
        """사용자 좌표계: 로봇 전방=X, 좌=Y (URDF X↔Y 변환)"""
        raw = cls._fk_raw(q)
        return np.array([raw[1], raw[0], raw[2]])

    @classmethod
    def ik(cls, target_xyz_m, q_init=None):
        target = np.array(target_xyz_m, dtype=float)

        # 워크스페이스 사전 검사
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

        # 여러 초기값으로 시도
        init_guesses = [
            q_ref.copy(),
            np.zeros(6),
            np.array([0.0, 1.0, -1.5, 0.0, -1.5, 0.0]),
            np.array([0.0, 0.5, -0.8, 0.0, -0.8, 0.0]),
            np.array([0.0, 1.5, -2.0, 0.0, -2.0, 0.0]),
            np.array([1.0, 0.5, -1.0, 0.5, -1.0, 0.0]),
            np.array([-1.0, 0.5, -1.0, -0.5, -1.0, 0.0]),
        ]
        rng = np.random.RandomState(42)
        for _ in range(5):
            q0 = q_ref + rng.uniform(-0.3, 0.3, 6)
            q0 = np.clip(q0, [lo for lo, hi in bounds], [hi for lo, hi in bounds])
            init_guesses.append(q0)

        best_q = None
        best_err = float('inf')
        for q0 in init_guesses:
            result = minimize(cost, q0, method='SLSQP',
                              bounds=bounds, options={'maxiter': 500, 'ftol': 1e-15})
            err = np.linalg.norm(cls.fk(result.x) - target)
            if err < best_err:
                best_err = err
                best_q = result.x.copy()
            if best_err < 0.001:
                break

        return best_err < 0.002, best_q, best_err * 1000


# ── 이동 함수 ────────────────────

last_ik_q = None

def move_to(piper, x_mm, y_mm, z_mm, rx_deg=0, ry_deg=85, rz_deg=0,
            move_mode=0x00, speed=50, duration=3.0):
    global last_ik_q

    if ROBOT_TYPE == "Midi":
        target_m = [x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0]
        success, q, err_mm = MidiKinematics.ik(target_m, last_ik_q)
        if not success:
            print(f"  IK 실패! 오차={err_mm:.1f}mm")
            return
        last_ik_q = q
        j_str = ', '.join(f'{math.degrees(a):.1f}' for a in q)
        print(f"  IK → [{j_str}]° (오차={err_mm:.2f}mm)")
        j = [rad_to_joint_unit(a) for a in q]
        end_time = time.time() + duration
        while time.time() < end_time:
            piper.MotionCtrl_2(0x01, 0x01, speed, 0x00)
            piper.JointCtrl(j[0], j[1], j[2], j[3], j[4], j[5])
            time.sleep(0.005)
    else:
        X, Y, Z = mm_to_unit(x_mm), mm_to_unit(y_mm), mm_to_unit(z_mm)
        RX, RY, RZ = deg_to_unit(rx_deg), deg_to_unit(ry_deg), deg_to_unit(rz_deg)
        end_time = time.time() + duration
        while time.time() < end_time:
            piper.MotionCtrl_2(0x01, move_mode, speed, 0x00)
            piper.EndPoseCtrl(X, Y, Z, RX, RY, RZ)
            time.sleep(0.01)


def gripper_control(piper, angle, effort=GRIPPER_EFFORT, wait=1.0):
    piper.GripperCtrl(angle, effort, 0x01, 0)
    time.sleep(wait)


def pick_up(piper, x, y, z, rx=TARGET_RX, ry=TARGET_RY, rz=TARGET_RZ):
    approach_z = z + APPROACH_HEIGHT
    lift_z = z + LIFT_HEIGHT

    print("[1/5] 그리퍼 열기")
    gripper_control(piper, GRIPPER_OPEN)

    print(f"[2/5] 접근 위치 이동 (Z={approach_z})")
    move_to(piper, x, y, approach_z, rx, ry, rz, speed=TRANSIT_SPEED)

    print(f"[3/5] 물건까지 하강 (Z={z})")
    move_to(piper, x, y, z, rx, ry, rz, move_mode=0x02, speed=APPROACH_SPEED)

    print("[4/5] 그리퍼 닫기")
    gripper_control(piper, GRIPPER_CLOSE)

    print(f"[5/5] 들어올리기 (Z={lift_z})")
    move_to(piper, x, y, lift_z, rx, ry, rz, move_mode=0x02, speed=APPROACH_SPEED)

    print("픽업 완료!")


def main():
    print(f"[{ROBOT_TYPE}] CAN 포트 '{CAN_PORT}' 연결 중...")
    piper = C_PiperInterface(can_name=CAN_PORT)
    piper.ConnectPort()

    # Enable (ROS 드라이버 방식)
    print("로봇 Enable 중...")
    start = time.time()
    while True:
        if time.time() - start > 10:
            print("Enable 시간 초과!")
            return
        enable_flag = (
            piper.GetArmLowSpdInfoMsgs().motor_1.foc_status.driver_enable_status and
            piper.GetArmLowSpdInfoMsgs().motor_2.foc_status.driver_enable_status and
            piper.GetArmLowSpdInfoMsgs().motor_3.foc_status.driver_enable_status and
            piper.GetArmLowSpdInfoMsgs().motor_4.foc_status.driver_enable_status and
            piper.GetArmLowSpdInfoMsgs().motor_5.foc_status.driver_enable_status and
            piper.GetArmLowSpdInfoMsgs().motor_6.foc_status.driver_enable_status
        )
        piper.EnableArm(7)
        piper.GripperCtrl(0, 1000, 0x01, 0)
        if enable_flag:
            break
        time.sleep(0.5)
    print("로봇 Enable 완료!")

    try:
        pick_up(piper, TARGET_X, TARGET_Y, TARGET_Z)
    except KeyboardInterrupt:
        print("\n사용자 중단")
    except Exception as e:
        print(f"오류 발생: {e}")
    finally:
        piper.DisableArm(7)


if __name__ == "__main__":
    main()
