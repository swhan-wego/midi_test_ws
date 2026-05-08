#!/usr/bin/env python3
"""Midi/Piper 그리퍼 단독 테스트 스크립트

사용법:
  python3 gripper_test.py

CAN 포트와 열림/닫힘 값, 토크를 인자로 조절 가능:
  python3 gripper_test.py --can can1 --effort 500
"""

import time
import argparse
from piper_sdk import C_PiperInterface


def enable_robot(piper, timeout=10):
    print("로봇 Enable 중...")
    start = time.time()
    while True:
        if time.time() - start > timeout:
            print("Enable 시간 초과!")
            return False
        ok = (
            piper.GetArmLowSpdInfoMsgs().motor_1.foc_status.driver_enable_status
            and piper.GetArmLowSpdInfoMsgs().motor_2.foc_status.driver_enable_status
            and piper.GetArmLowSpdInfoMsgs().motor_3.foc_status.driver_enable_status
            and piper.GetArmLowSpdInfoMsgs().motor_4.foc_status.driver_enable_status
            and piper.GetArmLowSpdInfoMsgs().motor_5.foc_status.driver_enable_status
            and piper.GetArmLowSpdInfoMsgs().motor_6.foc_status.driver_enable_status
        )
        piper.EnableArm(7)
        piper.GripperCtrl(0, 1000, 0x01, 0)
        if ok:
            break
        time.sleep(0.5)
    print("Enable 완료!")
    return True


def gripper_cmd(piper, angle, effort, duration=1.5):
    """그리퍼 명령을 duration 동안 연속 전송"""
    end_time = time.time() + duration
    while time.time() < end_time:
        piper.GripperCtrl(angle, effort, 0x01, 0)
        time.sleep(0.005)


def print_gripper_status(piper):
    """그리퍼 현재 상태 출력"""
    g = piper.GetArmGripperMsgs()
    print(f"  [GetArmGripperMsgs 전체] {g}")
    gs = g.gripper_state
    print(f"  [gripper_state] {gs}")
    print(f"  위치: {gs.grippers_angle}  (raw)  = {gs.grippers_angle / 1000.0:.3f}mm")
    print(f"  토크: {gs.grippers_effort}  (raw)  = {gs.grippers_effort / 1000.0:.3f}N·m")
    print(f"  FOC: {gs.foc_status}")
    print(f"  Hz: {g.Hz:.1f}")
    # 제어 명령 피드백도 확인
    try:
        gc = piper.GetArmGripperCtrl()
        print(f"  [GetArmGripperCtrl] {gc}")
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="그리퍼 테스트")
    parser.add_argument("--can", default="can0", help="CAN 포트 (기본: can0)")
    parser.add_argument("--open", type=float, default=25.0,
                        help="열림 위치 mm (기본: 25)")
    parser.add_argument("--effort", type=int, default=800,
                        help="토크 0.001N·m (기본: 800 = 0.8N·m)")
    args = parser.parse_args()

    open_val = int(args.open * 1000)  # mm → 0.001mm
    effort = args.effort

    print(f"CAN: {args.can}, 열림: {args.open}mm, 토크: {effort * 0.001:.1f}N·m")

    piper = C_PiperInterface(can_name=args.can)
    piper.ConnectPort()

    if not enable_robot(piper):
        return

    try:
        while True:
            print("\n[명령] o=열기  c=닫기  s=상태  e=토크변경  q=종료")
            cmd = input("> ").strip().lower()

            if cmd == "o":
                print(f"그리퍼 열기 ({args.open}mm, {effort*0.001:.1f}N·m)...")
                gripper_cmd(piper, open_val, effort)
                print_gripper_status(piper)

            elif cmd == "c":
                print(f"그리퍼 닫기 (토크: {effort*0.001:.1f}N·m)...")
                gripper_cmd(piper, 0, effort)
                print_gripper_status(piper)

            elif cmd == "s":
                print_gripper_status(piper)

            elif cmd == "e":
                try:
                    val = input("토크 (0.001N·m, 0~5000): ").strip()
                    effort = int(val)
                    print(f"토크 변경: {effort * 0.001:.1f}N·m")
                except ValueError:
                    print("숫자를 입력하세요")

            elif cmd == "q":
                break
            else:
                print("o/c/s/e/q 중 하나를 입력하세요")

    except KeyboardInterrupt:
        print("\n중단")
    finally:
        piper.DisableArm(7)
        print("로봇 Disable, 종료.")


if __name__ == "__main__":
    main()
