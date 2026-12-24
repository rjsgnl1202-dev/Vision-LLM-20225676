import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==================== 직접 조절하는 값 ====================
FLIP_CODE = 0           # 0: 상하 반전 (수업 코드와 동일). 화면이 거꾸로 보이면 1로 변경
SHOW_MASK = False       # True: 초록 mask 창도 같이 표시 (색 범위 맞출 때 사용)

# 초록 공 LAB 범위 (L: 밝기, A: 작을수록 초록, B: 클수록 노랑)
lower_ball_lab = np.array([30, 60, 90], dtype=np.uint8)
upper_ball_lab = np.array([230, 115, 180], dtype=np.uint8)

MIN_BALL_AREA = 500     # 이보다 작은 초록 영역은 잡음으로 보고 무시 (픽셀 수)
MAX_LOST_FRAMES = 30    # 공이 가려졌을 때 예측을 이어갈 최대 프레임 수

angle_threshold = 160   # 손가락 펼쳐짐 여부 판단 각도 임계값
# =========================================================


# -------------------- 손 검출 설정 --------------------
base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=2)
hand_detector = vision.HandLandmarker.create_from_options(options)
connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

finger_tips = (4, 8, 12, 16, 20)  # 손가락 끝 landmark의 index

# 각 손가락의 각도를 계산할 landmark index
finger_angle_points = (
    (1, 2, 3),      # 엄지
    (5, 6, 7),      # 검지
    (9, 10, 11),    # 중지
    (13, 14, 15),   # 약지
    (17, 18, 19),   # 소지
)


# 중간 점(p2) 기준으로 각도 계산하는 함수
def calculate_angle(p1, p2, p3):
    vector1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    vector2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])
    magnitude = np.linalg.norm(vector1) * np.linalg.norm(vector2)
    if magnitude == 0:
        return 0.0
    cosine = np.clip(np.dot(vector1, vector2) / magnitude, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


# 한 손에서 펼쳐진 손가락 개수를 세는 함수
def count_fingers(hand):
    count = 0
    for i1, i2, i3 in finger_angle_points:
        if calculate_angle(hand[i1], hand[i2], hand[i3]) >= angle_threshold:
            count += 1
    return count


# -------------------- 초록 공 검출 설정 --------------------
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


# 초록 공의 (중심, 반지름, mask)를 구하는 함수. 공이 없으면 중심과 반지름은 None
def detect_ball(frame):
    # 밝기(L)만 CLAHE로 보정한 뒤 초록색 영역 추출
    l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    lab = cv2.merge((clahe.apply(l), a, b))
    mask = cv2.inRange(lab, lower_ball_lab, upper_ball_lab)

    # 작은 잡음 제거 후 구멍 메우기
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=4)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return None, None, mask

    # 가장 큰 contour를 공으로 선택
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < MIN_BALL_AREA:
        return None, None, mask

    _, radius = cv2.minEnclosingCircle(contour)                      # 최소 외접원 반지름
    m = cv2.moments(contour)
    center = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]))    # 무게중심
    return center, int(radius), mask


# -------------------- Kalman Filter 설정 --------------------
# 상태 벡터: [x, y, vx, vy] / 측정 벡터: [x, y]
kalman = cv2.KalmanFilter(4, 2)
kalman.transitionMatrix = np.array(
    [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
kalman.measurementMatrix = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
kalman.processNoiseCov = np.diag([1e-2, 1e-2, 5e-2, 5e-2]).astype(np.float32)
kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0

found = False       # 공을 추적 중인지 여부
lost_count = 0      # 공이 연속으로 안 보인 프레임 수
ball_radius = 0     # 마지막으로 검출된 공의 반지름


# -------------------- 카메라 --------------------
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
if not cap.isOpened():
    print("카메라를 열 수 없습니다. 연결을 확인하고 sudo systemctl restart nvargus-daemon 후 다시 실행하세요.")

while True:
    ret, frame = cap.read()

    if not ret:
        break
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame = cv2.flip(frame, FLIP_CODE)
    h, w = frame.shape[:2]

    # ---------- 1. 검출: 화면에 그리기 전에 먼저 끝내기 ----------
    # (초록 skeleton을 먼저 그리면 그 선이 초록 공으로 잡힐 수 있음)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hand_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    center, radius, ball_mask = detect_ball(frame)

    # ---------- 2. Kalman Filter로 공 추적 ----------
    if center is not None:
        # 최초 검출: 현재 위치에서 시작
        if not found:
            kalman.statePost = np.array([[center[0]], [center[1]], [0], [0]], dtype=np.float32)
            kalman.errorCovPost = np.eye(4, dtype=np.float32)
            found = True
        lost_count = 0
        ball_radius = radius

        # 공이 보임 -> Prediction & Update
        kalman.predict()
        state = kalman.correct(np.array([[center[0]], [center[1]]], dtype=np.float32))

    elif found:
        # 공이 가려짐 -> Prediction만
        state = kalman.predict()
        lost_count += 1
        if lost_count > MAX_LOST_FRAMES:
            found = False   # 너무 오래 안 보이면 추적 종료

    # ---------- 3. 손 그리기 ----------
    labels = ["Left" if hd[0].category_name == "Right" else "Right" for hd in result.handedness]
    finger_texts = []

    for label, hand in zip(labels, result.hand_landmarks):
        finger_texts.append(f"{label}: {count_fingers(hand)}")
        points = [(int(p.x * w), int(p.y * h)) for p in hand]

        for c in connections:
            cv2.line(frame, points[c.start], points[c.end], (0,255,0), 2)
        for i, point in enumerate(points):
            color = (0,0,255) if i in finger_tips else (255,0,0)
            cv2.circle(frame, point, 6 if i in finger_tips else 4, color, -1)

    # ---------- 4. 공 그리기 ----------
    # 검출된 위치: 파란 원
    if center is not None:
        cv2.circle(frame, center, radius, (255,0,0), 3)
        cv2.circle(frame, center, 5, (255,0,0), -1)

    # Kalman 추정 위치: 노란 원
    if found:
        ball_pos = (int(state[0, 0]), int(state[1, 0]))
        cv2.circle(frame, ball_pos, ball_radius, (0,255,255), 2)
        cv2.circle(frame, ball_pos, 5, (0,255,255), -1)

    # ---------- 5. 글자 표시 ----------
    if center is not None:
        ball_text = "Ball: visible"
    elif found:
        ball_text = "Ball: predicted"
    else:
        ball_text = "Ball: none"

    fingers_text = "Fingers  " + (" / ".join(finger_texts) if finger_texts else "-")
    cv2.putText(frame, f"Hands: {len(result.hand_landmarks)}", (20,35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    cv2.putText(frame, fingers_text, (20,70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    cv2.putText(frame, ball_text, (20,105), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    cv2.imshow("Hand + Green Ball", frame)
    if SHOW_MASK:
        cv2.imshow("Green Mask", ball_mask)

hand_detector.close()
cap.release()
cv2.destroyAllWindows()
