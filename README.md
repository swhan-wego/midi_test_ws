# midi_test_ws

Midi / Piper 로봇팔 테스트 및 유틸리티 스크립트 모음입니다.  
카메라 캘리브레이션, QR/AprilTag 추적, Pick-Up 제어, 중력 보상 등의 기능을 포함합니다.

## 환경

| 항목 | 내용 |
|------|------|
| 로봇 | AgileX Midi / Piper |
| SDK | `piper_sdk` (CAN 인터페이스) |
| 미들웨어 | ROS2 (일부 스크립트) |
| GUI | PyQt5 |
| 비전 | OpenCV |

## 디렉토리 구조

```
midi_test_ws/
├── camera_calib_ui.py       # 카메라 내부 파라미터 캘리브레이션 GUI
├── qr_tracker_ui.py         # QR 코드 3D 추적 GUI
├── apriltag_approach_ui.py  # AprilTag → 로봇팔 접근 GUI (ROS2)
├── apriltag_follow_ui.py    # AprilTag 비주얼 서보잉 GUI (ROS2)
├── pick_up_ui.py            # Pick-Up 제어 GUI
├── pick_up.py               # Pick-Up 스크립트 (GUI 없음)
├── gravity_comp_ui.py       # 중력 보상 테스트 GUI
├── gripper_test.py          # 그리퍼 단독 테스트
├── fk_verify.py             # 순기구학(FK) 검증
├── launch_rsp.py            # robot_state_publisher 실행 launch
├── camera_calib.json        # 캘리브레이션 결과 (JSON)
├── camera_calib.npz         # 캘리브레이션 결과 (NumPy)
└── joint_cal.json           # 관절 오프셋 캘리브레이션
```

## 스크립트 설명

### 카메라 캘리브레이션

#### `camera_calib_ui.py`
체스보드 또는 ChArUco 패턴으로 카메라 내부 파라미터(K, D)를 캘리브레이션합니다.

- 라이브 프리뷰 + 패턴 자동 감지 및 오버레이
- 안정 시 자동 캡처 또는 수동 캡처
- 왜곡 보정 프리뷰 토글
- 결과를 `camera_calib.json` / `camera_calib.npz` 로 저장

```bash
python3 camera_calib_ui.py
```

---

### 비전 추적

#### `qr_tracker_ui.py`
캘리브레이션 파일을 불러와 QR 코드의 3D 위치·자세를 실시간 추적합니다.

- 지원 디코더: pyzbar / WeChatQRCode / QRCodeDetectorAruco
- solvePnP로 카메라 기준 상대 위치(x, y, z) 및 자세(rx, ry, rz) 추정
- 좌표축 오버레이 (X=빨강, Y=초록, Z=파랑)
- 추적 로그 및 CSV 저장

```bash
python3 qr_tracker_ui.py
```

#### `apriltag_approach_ui.py`
ROS2 `/apriltag/*` 토픽을 구독하여 감지된 AprilTag 방향으로 로봇팔을 접근시킵니다.

구독 토픽:
- `/apriltag/poses` (PoseArray) — 태그 6DoF 포즈
- `/apriltag/tag_info` (String) — `"id,x,y,z,qx,qy,qz,qw"` CSV
- `/apriltag/image` (Image) — 시각화 이미지

```bash
# apriltag_detector 노드 실행 후
python3 apriltag_approach_ui.py
```

#### `apriltag_follow_ui.py`
AprilTag가 화면 중앙에 오도록 일정 거리를 유지하며 실시간 비주얼 서보잉합니다.  
TF 불필요 — 카메라 프레임 오차를 직접 로봇 이동량으로 변환합니다.

```bash
python3 apriltag_follow_ui.py
```

---

### 로봇 제어

#### `pick_up_ui.py`
지정한 3D 좌표의 물체를 집어 올리는 Pick-Up 제어 GUI입니다.

| 로봇 | 제어 방식 |
|------|-----------|
| Piper | `EndPoseCtrl` (카테시안) |
| Midi | `JointCtrl` + 수치 역기구학(IK) |

```bash
python3 pick_up_ui.py
```

#### `pick_up.py`
GUI 없는 Pick-Up 스크립트입니다. 파일 상단 설정값을 수정하여 사용합니다.

```python
CAN_PORT    = "can0"
ROBOT_TYPE  = "Midi"   # "Midi" 또는 "Piper"
TARGET_X    = 50.0     # mm
TARGET_Y    = 0.0
TARGET_Z    = 150.0
```

```bash
python3 pick_up.py
```

#### `gravity_comp_ui.py`
손으로 로봇을 자유롭게 움직이며 웨이포인트를 기록하고 재생하는 GUI입니다.

| 로봇 | 중력 보상 방식 |
|------|----------------|
| Midi | 고속 위치 추종 (현재 위치를 즉시 재명령) |
| Piper | MIT 모드 (kp=0, kd=댐핑만 적용) |

```bash
python3 gravity_comp_ui.py
```

#### `gripper_test.py`
그리퍼 열림/닫힘 동작을 단독으로 테스트합니다.

```bash
python3 gripper_test.py
python3 gripper_test.py --can can1 --effort 500
```

---

### 유틸리티

#### `fk_verify.py`
로봇 관절을 수동으로 움직인 후 SDK 관절값과 FK 계산 위치를 비교하여 FK 모델을 검증합니다.

```bash
python3 fk_verify.py
# Enter를 누를 때마다 현재 관절값 + FK 위치 출력
```

#### `launch_rsp.py`
`robot_state_publisher`를 단독 실행하는 ROS2 launch 스크립트입니다.

```bash
ros2 launch launch_rsp.py
```

---

## 캘리브레이션 파일

| 파일 | 내용 |
|------|------|
| `camera_calib.json` / `.npz` | 카메라 행렬(K), 왜곡 계수(D), RMS 오차 |
| `joint_cal.json` | 각 관절 오프셋 (도 단위) |

현재 캘리브레이션 RMS: **3.75 px** (640×480)

## 의존성

```bash
pip install PyQt5 opencv-python numpy scipy pyzbar
# piper_sdk는 별도 설치 필요
# ROS2 (apriltag_approach_ui, apriltag_follow_ui, launch_rsp 사용 시)
```
