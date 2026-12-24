# Claude(AI)가 만든 학습용 예제입니다. 수업 코드를 바탕으로 이해하기 쉽게 줄였습니다.
#
# 전체 흐름: 사진 한 장 받기 -> 손 찾기 -> 공 찾기 -> 그리기 -> 보여주기 (계속 반복)

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ===== 준비 1. 손 찾는 모델 =====
# 이미 학습된 모델 파일을 불러온다. 손 하나마다 관절 점 21개의 위치를 알려준다.
base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=2)
hand_detector = vision.HandLandmarker.create_from_options(options)

# 손가락마다 관절 점 3개씩 (점 번호는 MediaPipe가 정해 둔 것)
fingers = [
    (1, 2, 3),     # 엄지
    (5, 6, 7),     # 검지
    (9, 10, 11),   # 중지
    (13, 14, 15),  # 약지
    (17, 18, 19),  # 소지
]

# ===== 준비 2. 초록색 범위 =====
# LAB 색공간: L = 밝기, A = 작을수록 초록, B = 클수록 노랑
# BGR과 달리 밝기가 따로 있어서, 조명이 바뀌어도 색을 찾기 쉽다.
lower_green = np.array([30, 60, 90], dtype=np.uint8)
upper_green = np.array([230, 115, 180], dtype=np.uint8)


# 점 3개가 이루는 각도를 구한다. (b가 가운데 점)
# 손가락을 펴면 세 점이 일직선이라 180도에 가깝고, 굽히면 각도가 작아진다.
def get_angle(a, b, c):
    v1 = np.array([a.x - b.x, a.y - b.y, a.z - b.z])  # b에서 a로 가는 화살표
    v2 = np.array([c.x - b.x, c.y - b.y, c.z - b.z])  # b에서 c로 가는 화살표
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))  # 내적 공식
    cos = np.clip(cos, -1, 1)          # 계산 오차로 -1~1을 벗어나는 것 방지
    return np.degrees(np.arccos(cos))  # cos 값을 각도로 변환


# ===== 준비 3. 카메라 (수업 코드 그대로) =====
pipeline = (
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
    "nvvidconv ! "
    "video/x-raw, format=BGRx ! "
    "videoconvert ! "
    "video/x-raw, format=BGR ! "
    "queue leaky=downstream max-size-buffers=1 ! "
    "appsink drop=true max-buffers=1 sync=false"
)
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

while True:
    # ===== 1. 카메라에서 사진 한 장 받기 =====
    ret, frame = cap.read()
    if not ret:       # 사진을 못 받았으면 끝내기
        break
    frame = cv2.flip(frame, 0)  # 상하 반전. 화면이 거꾸로 보이면 0을 1로 바꾸기
    h, w = frame.shape[:2]      # 사진의 높이와 너비

    # ===== 2. 손 찾기 =====
    # OpenCV는 색 순서가 BGR, MediaPipe는 RGB라서 순서를 바꿔서 넣는다.
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hand_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    # ===== 3. 초록 공 찾기 =====
    # 손 그림보다 먼저 한다. 화면에 그린 것까지 공으로 착각하면 안 되기 때문이다.
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    mask = cv2.inRange(lab, lower_green, upper_green)      # 초록인 곳은 흰색, 나머지는 검은색

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # 작은 흰 점(잡음) 지우기
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=4)  # 공 안의 구멍 메우기

    # contour = 흰 덩어리의 테두리
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # ===== 4. 손 그리고 편 손가락 세기 =====
    count = 0
    for hand in result.hand_landmarks:
        # 모델이 주는 좌표는 0~1 비율이라, 너비와 높이를 곱해야 화면 위치가 된다.
        for p in hand:
            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 5, (0, 0, 255), -1)

        # 각도가 160도 이상이면 편 손가락으로 센다.
        for a, b, c in fingers:
            if get_angle(hand[a], hand[b], hand[c]) >= 160:
                count += 1

    # ===== 5. 공 그리기 =====
    # 초록 덩어리가 하나도 없으면 max()에서 에러가 나므로 먼저 확인한다.
    if len(contours) > 0:
        ball = max(contours, key=cv2.contourArea)        # 가장 큰 덩어리를 공으로 본다
        if cv2.contourArea(ball) > 500:                  # 너무 작으면 공이 아니라고 본다
            (x, y), radius = cv2.minEnclosingCircle(ball)  # 공을 감싸는 가장 작은 원
            cv2.circle(frame, (int(x), int(y)), int(radius), (255, 0, 0), 3)

    # ===== 6. 글자 쓰고 화면에 보여주기 =====
    cv2.putText(frame, f"Fingers: {count}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("Hand + Ball", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):  # q를 누르면 끝내기
        break

# ===== 정리 =====
hand_detector.close()
cap.release()
cv2.destroyAllWindows()
