#!/usr/bin/env python3
"""FK 검증: 각 관절을 수동으로 움직인 후 SDK 관절값과 FK 계산 위치를 비교

사용법:
  1. 로봇 토크를 끈 상태(또는 수동 모드)에서 관절을 손으로 움직임
  2. 이 스크립트 실행
  3. Enter를 누를 때마다 현재 관절값 + FK 위치 출력
  4. 실측값과 비교하여 FK 모델 정확도 확인
"""

import time
import math
import argparse
import numpy as np
from piper_sdk import C_PiperInterface


# ── FK 모델 (pick_up_ui.py와 동일) ────────────────────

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


# xacro 기반 파라미터
JOINTS = [
    ((0, 0, 0.05),       (0, 0, 0),                    -1),  # J1
    ((0, 0, 0.0235),     (-1.5708, 0, 0),              +1),  # J2
    ((-0.093969, -0.034202, 0), (0, 0, 0),             +1),  # J3
    ((0.048137, -0.067619, -0.0055), (1.5708, 0, 0.61087), +1),  # J4
    ((-0.00046798, 0, 0.042485), (-1.5708, -0.61087, 0), +1),  # J5
    ((0.059991, 0.042458, 1.7436e-05), (1.5708, -0.012784, 2.1817), +1),  # J6
]
TCP_OFFSET = (0, 0, 0.1)


def fk_raw(q):
    """URDF 좌표계 FK"""
    T = np.eye(4)
    for i, ((ox, oy, oz), (r, p, y), axis_sign) in enumerate(JOINTS):
        T = T @ _trans(ox, oy, oz) @ _rpy_matrix(r, p, y) @ _rot_z(axis_sign * q[i])
    T = T @ _trans(*TCP_OFFSET)
    return T


def fk_user(q):
    """사용자 좌표계 FK (X=전방, Y=좌) : URDF X↔Y 스왑"""
    T = fk_raw(q)
    pos = T[:3, 3]
    return np.array([pos[1], pos[0], pos[2]])


def read_joints_deg(piper):
    """SDK에서 관절 각도(°) 읽기"""
    js = piper.GetArmJointMsgs().joint_state
    raw = [js.joint_1, js.joint_2, js.joint_3,
           js.joint_4, js.joint_5, js.joint_6]
    return [r / 1000.0 for r in raw]


def print_status(piper, sample_num):
    """현재 관절값 + FK 위치 출력"""
    deg = read_joints_deg(piper)
    rad = [math.radians(d) for d in deg]
    pos = fk_user(rad) * 1000  # mm

    T = fk_raw(rad)
    urdf_pos = T[:3, 3] * 1000

    print(f"\n{'='*60}")
    print(f"  샘플 #{sample_num}")
    print(f"{'='*60}")
    print(f"  SDK 관절값 (°):")
    for i in range(6):
        print(f"    J{i+1}: {deg[i]:+8.2f}°  ({rad[i]:+.4f} rad)")
    print()
    print(f"  FK 위치 (사용자 좌표: X=전방, Y=좌):")
    print(f"    X: {pos[0]:+8.1f} mm")
    print(f"    Y: {pos[1]:+8.1f} mm")
    print(f"    Z: {pos[2]:+8.1f} mm")
    print()
    print(f"  FK 위치 (URDF 원본 좌표):")
    print(f"    X_urdf: {urdf_pos[0]:+8.1f} mm")
    print(f"    Y_urdf: {urdf_pos[1]:+8.1f} mm")
    print(f"    Z_urdf: {urdf_pos[2]:+8.1f} mm")
    print(f"{'='*60}")
    print(f"  → 그리퍼 끝단 실측값과 비교하세요.")
    print(f"    차이가 크면 axis_sign 또는 URDF 파라미터에 문제가 있습니다.")


def main():
    parser = argparse.ArgumentParser(description="FK 검증 도구")
    parser.add_argument("--can", default="can0", help="CAN 포트 (기본: can0)")
    args = parser.parse_args()

    print(f"CAN: {args.can} 연결 중...")
    piper = C_PiperInterface(can_name=args.can)
    piper.ConnectPort()
    time.sleep(1.0)

    print("\n" + "="*60)
    print("  FK 검증 도구")
    print("  - 로봇을 수동으로 움직인 후 Enter를 누르세요")
    print("  - SDK 관절값 + FK 계산 위치가 출력됩니다")
    print("  - 그리퍼 끝단을 자로 실측하여 비교하세요")
    print("  - 'q' 입력 시 종료")
    print("="*60)

    sample = 0
    try:
        while True:
            cmd = input("\n[Enter=측정, q=종료] > ").strip().lower()
            if cmd == "q":
                break
            sample += 1
            print_status(piper, sample)
    except KeyboardInterrupt:
        print("\n종료")


if __name__ == "__main__":
    main()
