# Claude(AI)가 만든 코드입니다. 수업 코드를 바탕으로 작성했습니다.
#
# 마음 진정 도우미 (1/2) vision.py : 눈
#   카메라로 사람을 찾고, 손 신호를 보면 얼굴로 심박수를 재서 talk.py에 알려준다.
#
# 실행: 터미널 2개. talk.py를 먼저 켜고, "준비됐습니다"가 나오면 vision.py를 켠다.
#
# 모드
#   WAIT    : YOLO로 사람을 찾고 손 신호를 기다린다
#             얼굴 옆에 손바닥 1초 = 심박수 재기 / 브이(V) 1초 = 말로 질문하기
#   MEASURE : 볼의 색을 30초 동안 모아서 심박수를 계산한다
#   TALK    : talk.py가 말하고 듣는 동안 자막과 호흡 원을 보여준다
#
# 두 프로그램은 JSON 파일로 이야기한다 (교안 06 A-7)
#   src/output/vision_event.json : vision -> talk  (사람 옴, 측정 시작, 움직임, 결과 ...)
#   src/output/talk_state.json   : talk -> vision  (말하는 중, 듣는 중, 호흡 안내 중 ...)
#
# 키: q = 종료 / s = 손바닥 대신 측정 시작 / m = 피부색 마스크와 움직임 값 보기
#     d = 시연 모드 켜기, 끄기 (기다리는 화면에서만)
#
# 시연 모드: 심박수를 계산하지 않고 DEMO_BPM에 적어 둔 예시 값을 쓴다.
#           켜져 있는 동안 화면에 "시연 모드 · 예시 값"이 계속 보이고, 기록에는 남지 않는다.
#
# 교안에 있는 것: 카메라(02-J), MediaPipe 손과 몸(02-M), HSV 피부색 마스크(02-B, 02-E),
#               Morphology(02-F), YOLO TensorRT(04), JSON으로 프로그램 나누기(06-A)
# 교안에 없는 것: "심박수 계산" 함수들 (get_still_time, get_pulse, remove_slow, get_bpm)
#
# 주의: 의료용이 아니라 참고용이다.

import json
import os
import time
from collections import deque
from functools import lru_cache

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# ==================== 직접 조절하는 값 ====================
FLIP_CODE = 0           # 수업 코드와 같은 값. 화면이 거꾸로 보이면 1로 바꾼다

HOLD_TIME = 1.0         # 손 신호를 이만큼 유지하면 인정한다 (초)
FINGER_ANGLE = 140      # 손가락 관절이 이 각도보다 펴져 있으면 "폈다"로 센다
HAND_TILT = 45          # 손이 이보다 더 기울었으면 신호로 보지 않는다 (도)
HAND_LOW = 4            # 손끝이 코보다 이만큼 넘게 아래면 신호로 보지 않는다 (두 눈 사이 거리 = 1, 팔짱 낀 손을 막으려고)
PERSON_CONF = 0.4       # YOLO가 사람이라고 믿는 기준
FACE_EVERY = 2          # 재는 동안 사진 2장마다 한 번 얼굴을 찾는다. 색은 모든 사진에서 읽는다
YOLO_EVERY = 5          # 사진 5장마다 한 번만 YOLO를 돌린다 (빠르게 하려고)
AWAY_TIME = 10          # 이만큼 자리를 비웠다가 오면 다시 인사한다 (초)

MEASURE_TIME = 30       # 측정 시간 (초)
MIN_BPM, MAX_BPM = 45, 180      # 이 범위 안에서만 심박수를 찾는다
GOOD_QUALITY = 0.35     # 신호 품질(0~1)이 이 이상이면 바로 믿는다
LOW_QUALITY = 0.15      # 이 사이라면 앞 절반과 뒤 절반의 값이 비슷할 때만 믿는다
SAME_BPM = 4            # "비슷하다"의 기준 (BPM)

DEMO_BPM = {"before": 120, "after": 88}     # 시연 모드의 예시 값: 처음, 호흡한 뒤
DEMO_TIME = 15          # 시연 모드의 측정 시간 (초)

# 움직임 기준. 너무 자주 멈추면 값을 키우고, 움직여도 모르면 줄인다 (m을 누르면 지금 값이 보인다)
TURN_LIMIT = 0.45       # 코가 두 눈의 가운데에서 벗어난 정도 (두 눈 사이 거리 = 1)
MOVE_LIMIT = 0.40       # 최근 0.5초 동안 얼굴이 움직인 거리 (두 눈 사이 거리 = 1)
MOVE_TIME = 0.5         # 움직임을 비교하는 시간 (초)
RESTART_TIME = 8        # 이보다 오래 움직이면 처음부터 다시 잰다 (초)
CANCEL_TIME = 25        # 이보다 오래 못 재면 측정을 그만둔다 (초)

# 피부색 HSV 범위. 빨강은 H가 0 근처와 179 근처에 나뉘어 있어서 범위가 두 개다
lower_skin1, upper_skin1 = np.array([0, 25, 50]), np.array([25, 200, 255])
lower_skin2, upper_skin2 = np.array([160, 25, 50]), np.array([179, 200, 255])
MIN_SKIN = 0.3          # 사각형 안에 피부색이 이 비율보다 적으면 마스크 계산에서 뺀다

EVENT_PATH = "src/output/vision_event.json"
STATE_PATH = "src/output/talk_state.json"
# ==========================================================


# ==================== 1. talk.py와 주고받기 (교안 06 A-7) ====================
# 임시 파일에 다 쓴 뒤 이름을 바꾼다. 그래야 상대가 쓰다 만 파일을 읽지 않는다
def send_event(event, **data):
    data.update(id=time.time(), event=event, demo=demo)
    with open(EVENT_PATH + ".tmp", "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False)
    os.replace(EVENT_PATH + ".tmp", EVENT_PATH)
    print("[보냄]", data)
    return data["id"]


# talk.py의 지금 상태를 읽는다. talk.py가 꺼져 있으면 None
def read_talk():
    try:
        with open(STATE_PATH, encoding="utf-8") as file:
            state = json.load(file)
    except (OSError, ValueError):
        return None
    return state if os.path.exists(f"/proc/{state['pid']}") else None


# ==================== 2. 모델 준비 ====================
yolo = YOLO("src/models/YOLO/yolo11n_int8.engine", task="detect")

# 수업 코드, heart_test.py와 같은 방식(사진 한 장씩 새로 찾기)
hand_detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task"),
    num_hands=3, min_hand_detection_confidence=0.4))
pose_detector = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="src/models/MediaPipe/pose_landmarker_full.task"),
    num_poses=1, min_pose_detection_confidence=0.4))


def detect(detector, frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return detector.detect(image)


# ==================== 3. YOLO: 가장 크게 보이는 사람 찾기 ====================
def find_person(frame):
    result = yolo.predict(source=frame, conf=PERSON_CONF, iou=0.5, classes=[0], verbose=False)[0]
    boxes = [box.xyxy[0].cpu().tolist() for box in result.boxes]
    if len(boxes) == 0:
        return None
    return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))


# ==================== 4. 손 신호 ====================
# 각 손가락의 각도를 계산할 점 번호: 엄지, 검지, 중지, 약지, 소지
finger_angle_points = ((1, 2, 3), (5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19))


# 가운데 점(p2)에서의 각도. 쭉 펴면 180도에 가깝다
def calculate_angle(p1, p2, p3):
    vector1 = np.array([p1.x - p2.x, p1.y - p2.y, p1.z - p2.z])
    vector2 = np.array([p3.x - p2.x, p3.y - p2.y, p3.z - p2.z])
    magnitude = np.linalg.norm(vector1) * np.linalg.norm(vector2)
    if magnitude == 0:
        return 0.0
    return np.degrees(np.arccos(np.clip(np.dot(vector1, vector2) / magnitude, -1.0, 1.0)))


# 손이 똑바로 선 방향에서 몇 도 기울었는지. 손목(0)에서 가운뎃손가락 뿌리(9)로 가는 방향을 본다
def get_tilt(hand, w, h):
    right = (hand[9].x - hand[0].x) * w
    up = (hand[0].y - hand[9].y) * h
    return abs(np.degrees(np.arctan2(right, up)))


# 손 모양을 "palm"(손바닥), "v"(브이), None(그 밖)으로 나눈다. 엄지는 사람마다 달라서 보지 않는다
def get_gesture(hand):
    opened = [bool(calculate_angle(hand[a], hand[b], hand[c]) >= FINGER_ANGLE)
              for a, b, c in finger_angle_points[1:]]
    if all(opened):
        return "palm"
    if opened == [True, True, False, False]:
        return "v"
    return None


# 화면 어디에 있든 손을 찾는다. (신호, 손 점들, 도움말)을 돌려준다
# 손은 보이는데 신호가 아니면, 무엇을 고치면 되는지 도움말로 알려준다
def find_gesture(frame, face):
    h, w = frame.shape[:2]
    lowest = h * 0.6                        # 얼굴을 못 찾았으면 화면 높이로 정한다
    if face is not None:
        lowest = face[0][1] + HAND_LOW * np.linalg.norm(face[1] - face[2])
    best = (None, None, "")
    for hand in detect(hand_detector, frame).hand_landmarks:
        gesture = get_gesture(hand)
        if hand[12].y * h > lowest:
            best = (None, hand, "손을 얼굴 옆까지 올려 주세요")
        elif get_tilt(hand, w, h) > HAND_TILT:
            best = (None, hand, "손을 똑바로 세워 주세요")
        elif gesture is None:
            best = (None, hand, "손가락을 쭉 펴 주세요")
        else:
            return gesture, hand, ""
    return best


# ==================== 5. 얼굴과 움직임 ====================
NOSE, LEFT_EYE, RIGHT_EYE = 0, 2, 5     # MediaPipe Pose가 정해 둔 점 번호


# 얼굴 점 3개(코, 왼쪽 눈, 오른쪽 눈)의 픽셀 위치. 얼굴이 없으면 None
def find_face(frame):
    h, w = frame.shape[:2]
    result = detect(pose_detector, frame)
    if len(result.pose_landmarks) == 0:
        return None
    points = result.pose_landmarks[0]
    return np.array([[points[i].x * w, points[i].y * h] for i in (NOSE, LEFT_EYE, RIGHT_EYE)])


# 두 볼의 사각형 (x1, y1, x2, y2) 두 개. 잴 수 없으면 빈 리스트
def find_cheeks(face, w, h):
    nose, left_eye, right_eye = face
    size = int(abs(left_eye[0] - right_eye[0]) * 0.22)  # 얼굴이 가까울수록 사각형도 커진다
    if size < 5:
        return []                       # 얼굴이 너무 멀거나 옆을 보고 있음
    boxes = []
    for eye in (left_eye, right_eye):
        x, y = int(eye[0]), int(nose[1])    # 볼의 위치 = 눈의 가로 위치, 코끝의 세로 위치
        if x - size < 0 or y - size < 0 or x + size > w or y + size > h:
            return []                   # 볼이 화면 밖으로 나감
        boxes.append((x - size, y - size, x + size, y + size))
    return boxes


# 화면에 보여줄 얼굴 상자 (x1, y1, x2, y2)
def get_face_box(face):
    size = int(np.linalg.norm(face[1] - face[2]) * 1.6)
    x, y = int(face[0][0]), int(face[0][1])
    return x - size, y - int(size * 1.3), x + size, y + size


face_history = deque()      # 최근 0.5초 동안의 (시각, 얼굴 점 3개)


# turn: 얼굴을 옆으로 돌린 정도, move: 최근 0.5초 동안 움직인 정도
def get_motion(face, now):
    nose, left_eye, right_eye = face
    eye_distance = np.linalg.norm(left_eye - right_eye) + 1e-9

    # 정면이면 코가 두 눈의 가운데에 있고, 고개를 돌리면 한쪽 눈으로 가까워진다
    turn = abs(nose[0] - (left_eye[0] + right_eye[0]) / 2) / eye_distance

    face_history.append((now, face))
    while now - face_history[0][0] > MOVE_TIME:
        face_history.popleft()
    center = face.mean(axis=0)
    move = max(np.linalg.norm(center - old.mean(axis=0)) for _, old in face_history) / eye_distance
    return turn, move


# ==================== 6. 피부색만 고르기 (교안 02-E, 02-F) ====================
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


# 피부는 255, 머리카락이나 안경은 0인 mask를 만든다
def get_skin_mask(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_skin1, upper_skin1) | cv2.inRange(hsv, lower_skin2, upper_skin2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)       # 작은 잡음 제거
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)      # 작은 구멍 메우기


# ==================== 7. 심박수 계산 (교안에 없는 부분) ====================
RATE = 30       # 계산할 때 쓰는 1초당 색 개수
GAP = 0.5       # 색 기록이 이 시간보다 오래 비어 있으면, 움직여서 빠진 부분으로 본다 (초)


# 움직인 시간을 빼고, 가만히 있던 시간만 쌓아서 센다
def get_still_time(times):
    steps = np.diff(times, prepend=times[0])
    return np.cumsum(np.where(steps > GAP, 0, steps))


# 1) 색 변화에서 맥박만 골라낸다. POS라는 공개된 방법이다. (Wang 외, 2017)
#    조명이 변하면 R, G, B가 같이 변하지만, 피가 늘고 줄 때는 G가 가장 크게 변한다.
#    그래서 R, G, B를 서로 빼 주면 조명 변화는 지워지고 맥박이 남는다.
#    used가 False인 곳(움직여서 빠진 부분)이 섞인 조각은 건너뛴다.
def get_pulse(colors, used):
    size = int(RATE * 1.6)              # 1.6초씩 잘라서 계산한다
    pulse = np.zeros(len(colors))
    for i in range(len(colors) - size + 1):
        if not used[i:i + size].all():
            continue
        part = colors[i:i + size]
        part = part / part.mean(axis=0)                 # 평균을 1로 맞춘다
        r, g, b = part[:, 0], part[:, 1], part[:, 2]
        x = g - b
        y = g + b - 2 * r
        p = x + y * x.std() / (y.std() + 1e-9)
        pulse[i:i + size] += p - p.mean()
    return pulse


# 2) 느린 변화를 뺀다. 주변 0.8초의 평균을 빼면, 느린 변화는 지워지고 빠른 맥박은 남는다.
def remove_slow(pulse):
    box = np.ones(int(RATE * 0.8))
    count = np.convolve(np.ones(len(pulse)), box, "same")
    return pulse - np.convolve(pulse, box, "same") / count


# 3) 맥박이 1분에 몇 번 반복되는지 찾는다. (FFT: 신호를 빠르기별로 나누는 계산)
def get_bpm(times, colors):
    # 사진 간격이 조금씩 다르므로, 일정한 간격으로 다시 맞춘다
    even_times = np.arange(times[0], times[-1], 1 / RATE)
    even_colors = np.column_stack([np.interp(even_times, times, colors[:, i]) for i in range(3)])

    # 움직여서 빠진 부분을 표시한다. 시각은 그대로 두므로 이어서 재도 박자가 어긋나지 않는다
    used = np.ones(len(even_times), dtype=bool)
    for i in np.where(np.diff(times) > GAP)[0]:
        used[(even_times > times[i]) & (even_times < times[i + 1])] = False

    pulse = remove_slow(get_pulse(even_colors, used))
    pulse = pulse * np.hanning(len(pulse))              # 양 끝을 부드럽게 줄인다

    size = max(RATE * 120, len(pulse))                  # 길게 늘려서 0.5 BPM 간격으로 본다
    power = np.abs(np.fft.rfft(pulse, size)) ** 2       # 빠르기별 세기
    bpms = np.fft.rfftfreq(size, 1 / RATE) * 60         # 각 칸이 몇 BPM인지
    in_range = (bpms >= MIN_BPM) & (bpms <= MAX_BPM)
    bpms, power = bpms[in_range], power[in_range]

    # 양옆보다 센 "봉우리" 중에서 가장 센 것이 심박수다. 범위의 맨 끝은 뺀다
    peak = np.zeros(len(power), dtype=bool)
    peak[1:-1] = (power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])
    bpm = bpms[np.argmax(np.where(peak, power, 0))]

    # 품질: 전체 세기 중에서 심박수 근처(앞뒤 5 BPM)에 모인 비율
    quality = power[np.abs(bpms - bpm) <= 5].sum() / (power.sum() + 1e-9)
    return bpm, quality


# 4) 이 값을 믿어도 되는지 정한다
def check_bpm(times, colors):
    bpm, quality = get_bpm(times, colors)
    if quality >= GOOD_QUALITY:
        return bpm, quality, True
    if quality < LOW_QUALITY:
        return bpm, quality, False
    # 애매하면 앞 절반과 뒤 절반을 따로 계산해 본다. 진짜 맥박이면 둘 다 비슷하게 나온다
    still = get_still_time(times)
    front, back = still <= still[-1] / 2, still >= still[-1] / 2
    parts = [get_bpm(times[part], colors[part])[0] for part in (front, back)]
    return bpm, quality, all(abs(part - bpm) <= SAME_BPM for part in parts)


# ==================== 8. 화면 꾸미기 ====================
# cv2.putText는 한글을 못 써서 PIL로 쓴다
FONT_FILES = [
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]
font_file = next((path for path in FONT_FILES if os.path.exists(path)), None)
if font_file is None:
    raise SystemExit("한글 폰트가 없습니다. sudo apt install fonts-nanum 을 실행한 뒤 다시 시작하세요.")

# 색은 OpenCV 순서인 B, G, R
WHITE, GRAY, DARK = (255, 255, 255), (190, 190, 190), (40, 30, 25)
MINT, YELLOW, RED = (190, 220, 90), (90, 210, 255), (90, 90, 255)


# 글자를 작은 그림으로 만든다. 같은 글자는 lru_cache가 기억해 두었다가 다시 쓴다 (빠르게 하려고)
@lru_cache(maxsize=100)
def make_text(text, size):
    font = ImageFont.truetype(font_file, size)
    x1, y1, x2, y2 = font.getbbox(text)
    image = Image.new("L", (int(x2 - x1) + 2, int(y2 - y1) + 2))
    ImageDraw.Draw(image).text((1 - x1, 1 - y1), text, font=font, fill=255)
    return np.array(image)[:, :, None] / 255.0


# center=True면 (x, y)가 글자의 한가운데, 아니면 왼쪽 위
def put_text(frame, text, x, y, size, color=WHITE, center=False):
    if not text.strip():
        return
    alpha = make_text(text, size)
    h, w = alpha.shape[:2]
    if center:
        x, y = x - w // 2, y - h // 2
    x, y = max(0, x), max(0, y)
    area = frame[y:y + h, x:x + w]
    alpha = alpha[:area.shape[0], :area.shape[1]]
    area[:] = (area * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


# 반투명한 어두운 판
def put_panel(frame, x1, y1, x2, y2, strength=0.65):
    area = frame[y1:y2, x1:x2]
    area[:] = cv2.addWeighted(area, 1 - strength, np.full_like(area, DARK), strength, 0)


# 긴 문장을 띄어쓰기에서 잘라 여러 줄로 만든다
def wrap_text(text, length=34):
    lines = [""]
    for word in text.split():
        if lines[-1] and len(lines[-1]) + len(word) + 1 > length:
            lines.append("")
        lines[-1] = (lines[-1] + " " + word).strip()
    return lines


# 화면 아래 자막. 길면 마지막 3줄까지만 보여준다
def put_subtitle(frame, title, text, color=MINT):
    h, w = frame.shape[:2]
    lines = wrap_text(text)[:3]
    top = h - 70 - 46 * len(lines)
    put_panel(frame, 0, top, w, h)
    put_text(frame, title, 40, top + 16, 24, color)
    for i, line in enumerate(lines):
        put_text(frame, line, 40, top + 54 + 46 * i, 34)


# 호흡 원: 들이쉴 때 커지고 내쉴 때 작아진다. 시간은 talk.py가 정한 값을 그대로 쓴다
def draw_breath(frame, state):
    h, w = frame.shape[:2]
    put_panel(frame, 0, 0, w, h, 0.55)
    passed = max(0.0, time.time() - state["start"])
    cycle = state["inhale"] + state["exhale"]
    step = min(int(passed / cycle), state["count"] - 1)
    t = min(passed - step * cycle, cycle)
    if t < state["inhale"]:
        size, text = t / state["inhale"], "들이쉬세요"
    else:
        size, text = 1 - (t - state["inhale"]) / state["exhale"], "내쉬세요"
    size = 0.5 - 0.5 * np.cos(np.pi * size)         # 부드럽게 커지고 작아지게
    center = (w // 2, h // 2 - 20)
    cv2.circle(frame, center, 230, GRAY, 2, cv2.LINE_AA)
    cv2.circle(frame, center, int(90 + 140 * size), MINT, -1, cv2.LINE_AA)
    put_text(frame, text, center[0], center[1], 46, DARK, center=True)
    put_text(frame, f"{step + 1} / {state['count']}", w // 2, h - 70, 34, WHITE, center=True)


# 최근 6초 동안 볼의 초록색이 변한 모양. 화면용이고, 심박수는 위의 get_bpm으로 계산한다
def draw_wave(frame, x, y, w, h):
    recent = [(t, c[1]) for t, c in zip(times[-200:], colors[-200:]) if times[-1] - t < 6]
    if len(recent) < 20:
        return
    t, green = np.array(recent).T
    smooth = np.convolve(np.pad(green, 5, mode="edge"), np.ones(11) / 11, "valid")
    wave = green - smooth
    wave = wave / (np.abs(wave).max() + 1e-9)
    points = np.column_stack([x + w - (t[-1] - t) / 6 * w, y + h / 2 - wave * h / 2]).astype(np.int32)
    cv2.polylines(frame, [points], False, MINT, 2, cv2.LINE_AA)


# ==================== 9. 카메라 (교안 02-J) ====================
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
os.makedirs("src/output", exist_ok=True)
cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
if not cap.isOpened():
    raise SystemExit("카메라를 열 수 없습니다. sudo systemctl restart nvargus-daemon 후 다시 실행하세요.")
if read_talk() is None:
    print("talk가 꺼져 있습니다. 심박수만 재고, 음성 안내는 나오지 않습니다.")


# ==================== 10. 반복 ====================
WINDOW = "Calm Helper"
HELP = "얼굴 옆에 손바닥 1초: 심박수 재기 / 브이 1초: 질문하기"

demo = False                # 시연 모드. 처음에는 항상 꺼져 있다
mode = "WAIT"
kind = "before"             # before: 처음 잰 값, after: 호흡한 뒤 다시 잰 값
message = ""                # 화면 위에 남겨 두는 마지막 결과
event_id = 0                # talk.py가 처리해 주기를 기다리는 이벤트

person, face, seen_person, greeted = None, None, -99, False
gesture, gesture_start, gesture_seen = None, 0, 0

times, colors = [], []              # 사각형 전체의 평균 색
skin_times, skin_colors = [], []    # 피부색만의 평균 색
measured = 0                # 가만히 있던 시간의 합
still_since = 0             # 마지막으로 가만히 있던 시각
seen_face = 0               # 마지막으로 얼굴이 보인 시각
warn_text, warn_start, warn_sent = "", 0, 0

show_mask = False
count = 0
fps = 0.0
last_now = 0


def clear_colors():
    for data in (times, colors, skin_times, skin_colors):
        data.clear()


# 움직임을 알아채기 직전도 이미 흔들렸을 수 있으니 지운다
def drop_after(limit):
    for time_list, color_list in ((times, colors), (skin_times, skin_colors)):
        while time_list and time_list[-1] > limit:
            time_list.pop()
            color_list.pop()


def start_measure(new_kind, now):
    global mode, kind, message, measured, still_since, seen_face, warn_text
    mode, kind, message, warn_text = "MEASURE", new_kind, "", ""
    global face, boxes, turn, move, tries, finds, report_time
    face, boxes, turn, move = None, [], 0, 0
    tries = finds = 0
    measured, still_since, seen_face, report_time = 0, now, now, now
    face_history.clear()
    clear_colors()


while True:
    ret, frame = cap.read()
    if not ret:
        print("카메라 영상이 끊겼습니다.")
        break
    now = max(time.perf_counter(), last_now + 0.001)
    if last_now:
        fps = 0.9 * fps + 0.1 / (now - last_now)
    last_now = now
    count += 1

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("m"):
        show_mask = not show_mask
    if key == ord("d") and mode == "WAIT":
        demo = not demo
        message = ""
        print("[시연 모드]", "켜짐 (예시 값)" if demo else "꺼짐")

    frame = cv2.flip(frame, FLIP_CODE)
    h, w = frame.shape[:2]
    talk = read_talk()

    # ---------- WAIT: 사람을 찾고 손 신호를 기다린다 ----------
    if mode == "WAIT":
        if count % YOLO_EVERY == 0:
            person = find_person(frame)
            face = find_face(frame) if person is not None else None
        if person is not None:
            seen_person = now
            if not greeted:                         # 이벤트: 사람이 나타남
                greeted = True
                send_event("person")
        elif now - seen_person > AWAY_TIME:
            greeted = False

        found, hand, hint = find_gesture(frame, face) if now - seen_person < 2 else (None, None, "")
        if found is not None:
            if found != gesture:                    # 새로운 신호가 시작됨
                gesture, gesture_start = found, now
            gesture_seen = now
        elif now - gesture_seen > 0.5:              # 한두 장 놓친 것은 봐준다
            gesture = None
        held = now - gesture_start if gesture else 0

        if face is not None:
            x1, y1, x2, y2 = get_face_box(face)
            cv2.rectangle(frame, (x1, y1), (x2, y2), MINT, 2, cv2.LINE_AA)
        if hand is not None:
            for point in hand:
                cv2.circle(frame, (int(point.x * w), int(point.y * h)), 5, YELLOW if found else GRAY, -1, cv2.LINE_AA)
            tip = hand[12]                          # 가운뎃손가락 끝 위에 진행 원을 그린다
            spot = (int(tip.x * w), max(40, int(tip.y * h) - 45))
            cv2.ellipse(frame, spot, (28, 28), -90, 0, min(1, held / HOLD_TIME) * 360, YELLOW, 7, cv2.LINE_AA)

        if key == ord("s") or (gesture == "palm" and held >= HOLD_TIME):
            start_measure("before", now)
            send_event("start")
            gesture = None
        elif gesture == "v" and held >= HOLD_TIME:
            gesture = None
            if talk:
                mode, event_id = "TALK", send_event("ask")
            else:
                message = "talk.py를 켜면 질문할 수 있어요"

        put_panel(frame, 0, 0, w, 74)
        put_text(frame, message or "마음 진정 도우미", 40, 20, 34, MINT)
        if talk and talk["state"] == "speak":
            put_subtitle(frame, "도우미", talk["text"])
        else:
            put_subtitle(frame, "손 신호" if talk else "음성 꺼짐 (talk 파일을 먼저 켜 주세요)",
                         hint or (HELP if person is not None else "카메라 앞으로 와 주세요"), MINT if talk else RED)

    # ---------- MEASURE: 볼의 색을 모은다 ----------
    elif mode == "MEASURE":
        new_face = count % FACE_EVERY == 0          # 이번 사진에서 얼굴을 새로 찾았는지
        if new_face:
            face = find_face(frame)
            boxes = find_cheeks(face, w, h) if face is not None else []
            tries += 1
            finds += face is not None

        # warning이 비어 있으면 가만히 정면을 보고 있는 것이다
        warning = ""
        if face is not None:
            seen_face = now
            if new_face:
                turn, move = get_motion(face, now)
            if turn > TURN_LIMIT:
                warning = "카메라를 봐 주세요"
            elif move > MOVE_LIMIT:
                warning = "움직이지 말고 가만히 있어 주세요"
            elif not boxes:
                warning = "화면 가운데로 가까이 오세요"
        elif now - seen_face > MOVE_TIME:           # 한두 장 놓친 것은 봐준다
            warning = "얼굴이 안 보여요"

        rois = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes]
        masks = [get_skin_mask(roi) for roi in rois]

        if warning:
            if now - still_since < MOVE_TIME:
                drop_after(still_since - MOVE_TIME)
            if now - still_since > RESTART_TIME:    # 오래 움직였으면 처음부터
                clear_colors()
            # 같은 경고가 1초 넘게 이어지면 음성으로도 알린다. 6초에 한 번만
            if warning != warn_text:
                warn_start = now
            if now - warn_start > 1 and now - warn_sent > 6:
                warn_sent = now
                send_event("move", text=warning)
        elif boxes:
            still_since = now
            # 많은 픽셀을 평균 내면 작은 색 변화도 보인다. cv2.mean의 결과는 B, G, R 순서다
            blue, green, red = np.mean([cv2.mean(roi)[:3] for roi in rois], axis=0)
            colors.append([red, green, blue])
            times.append(now)
            if all(mask.mean() / 255 >= MIN_SKIN for mask in masks):
                blue, green, red = np.mean([cv2.mean(roi, mask)[:3] for roi, mask in zip(rois, masks)], axis=0)
                skin_colors.append([red, green, blue])
                skin_times.append(now)
        warn_text = warning
        measured = get_still_time(np.array(times))[-1] if times else 0

        # 잘 안 될 때 원인을 알 수 있게 3초마다 상태를 적는다
        if now - report_time > 3:
            report_time = now
            print(f"[측정] {measured:.0f}초 모음, 얼굴 찾음 {finds}/{tries}, "
                  f"돌림 {turn:.2f}, 이동 {move:.2f}, FPS {fps:.0f}, {warning or '정상'}")

        # 화면 표시: 색을 다 읽은 뒤에 그린다
        for (x1, y1, x2, y2), mask in zip(boxes, masks):
            if show_mask:
                frame[y1:y2, x1:x2][mask == 0] = (255, 0, 0)    # 계산에서 빠지는 곳을 파랗게
            cv2.rectangle(frame, (x1, y1), (x2, y2), RED if warning else MINT, 2, cv2.LINE_AA)
        goal = DEMO_TIME if demo else MEASURE_TIME
        left = max(0, goal - measured)
        put_panel(frame, 0, 0, w, 74)
        put_text(frame, "호흡 후 다시 재는 중" if kind == "after" else "심박수 재는 중", 40, 20, 34, MINT)
        put_text(frame, f"{left:.0f}초 남음", w - 220, 20, 34)
        cv2.rectangle(frame, (0, 74), (int(w * min(1, measured / goal)), 82), MINT, -1)
        if warning:
            put_subtitle(frame, "잠깐 멈췄어요" if times else "처음부터 다시 재요", warning, RED)
        else:
            put_subtitle(frame, "측정 중", "카메라를 보고 편하게 있어 주세요")
            draw_wave(frame, w - 460, h - 100, 420, 70)
        if show_mask:
            put_text(frame, f"돌림 {turn:.2f}  이동 {move:.2f}  FPS {fps:.0f}", 40, 150, 28, YELLOW)

        # 다 모았으면 계산한다
        if demo and measured >= goal:       # 시연 모드: 계산하지 않고 예시 값을 쓴다
            message = f"심박수 {DEMO_BPM[kind]} BPM (예시 값)"
            event_id = send_event("result", bpm=DEMO_BPM[kind], kind=kind)
            mode = "TALK"
        elif measured >= goal:
            use_skin = len(skin_times) >= 0.9 * len(times)
            if not use_skin:
                print("피부색을 잘 못 찾아서 마스크 없이 계산했습니다. m을 눌러 확인하세요.")
            t = np.array(skin_times if use_skin else times)
            c = np.array(skin_colors if use_skin else colors)
            bpm, quality, trusted = check_bpm(t, c)
            print(f"심박수 {bpm:.0f} BPM, 품질 {quality:.2f}, "
                  f"{'믿을 만함' if trusted else '신호 약함'}, FPS {len(times) / measured:.1f}")
            if trusted:
                message = f"심박수 {bpm:.0f} BPM (참고용)"
                event_id = send_event("result", bpm=int(round(bpm)), quality=round(float(quality), 2), kind=kind)
            else:                   # 믿을 수 없는 숫자는 보여주지 않는다
                message = "신호가 약해요. 밝은 곳에서 다시 재 주세요"
                event_id = send_event("weak")
            mode = "TALK"
        elif now - still_since > CANCEL_TIME:
            message = "측정을 그만뒀어요"
            mode, event_id = "TALK", send_event("cancel")

    # ---------- TALK: talk.py가 끝낼 때까지 자막을 보여준다 ----------
    else:
        if talk is None:
            mode = "WAIT"
        elif talk["done"] >= event_id:
            if talk["state"] == "remeasure":        # 호흡이 끝났으니 다시 잰다
                start_measure("after", now)
            else:
                mode = "WAIT"
        elif talk["state"] == "breathe":
            draw_breath(frame, talk)
        else:
            put_panel(frame, 0, 0, w, 74)
            put_text(frame, message or "마음 진정 도우미", 40, 20, 34, MINT)
            if talk["state"] == "listen":
                left = max(0, talk["start"] + talk["seconds"] - time.time())
                put_subtitle(frame, f"듣고 있어요  {left:.0f}", "지금 말씀하세요", YELLOW)
                cv2.circle(frame, (w - 80, h - 60), 16 + int(6 * np.sin(now * 6)), RED, -1, cv2.LINE_AA)
            elif talk["state"] == "think":
                put_subtitle(frame, "생각하고 있어요", talk["text"])
            else:
                put_subtitle(frame, "도우미", talk["text"])
        # 말하는 동안 자리를 비운 것으로 세지 않는다
        seen_person = now

    # 시연 모드 표시는 어떤 화면에서든 맨 위에 그린다
    if demo:
        put_panel(frame, 30, 94, 370, 140, 0.9)
        put_text(frame, "시연 모드 · 예시 값", 46, 102, 28, YELLOW)
    cv2.imshow(WINDOW, frame)

hand_detector.close()
pose_detector.close()
cap.release()
cv2.destroyAllWindows()
