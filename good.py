# Claude(AI)가 만든 예제입니다. 수업 코드를 바탕으로 작성했습니다.
#
# 얼굴 영상으로 심박수 재기
#   심장이 뛸 때마다 얼굴의 피가 늘었다 줄면서, 피부색이 눈에 안 보일 만큼 조금씩 변한다.
#   볼의 평균 색을 30초 동안 모아서, 색이 1분에 몇 번 변했는지 센다.
#
# 흐름: 사진 받기 -> 볼 찾기 -> 피부색만 고르기 -> 평균 색 저장 (30초 반복) -> 심박수 계산 -> 화면에 표시
#
# 앉아도 되고 서도 된다. 재는 동안에만 멈춰서 카메라를 본다.
# 얼굴을 돌리거나 움직이면 멈추라고 알리고, 그 부분은 계산에서 뺀다.
#   잠깐 움직임: 다시 가만히 있으면 이어서 잰다
#   3초 넘게 움직임: 처음부터 다시 잰다
#
# 조작: s = 측정 시작 / q = 종료
#       m = 피부색 마스크 보기 (파랗게 칠해진 곳이 계산에서 빠지는 곳)와 움직임 값(돌림, 이동) 보기
#
# 교안에 있는 것: 카메라 열기(02-J), MediaPipe Pose(02-M), ROI와 평균(01, 02),
#               HSV 피부색 마스크(02-B, 02-E), Morphology(02-F), FPS(04-F)
# 교안에 없는 것: "심박수 계산" 함수들 (get_still_time, get_pulse, remove_slow, get_bpm)
#
# 주의: 의료용이 아니라 참고용이다.

import os
import time
from collections import deque
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

# ===== 직접 조절하는 값 =====
FLIP_CODE = 0          # 수업 코드와 같은 값. 화면이 거꾸로 보이면 1로 바꾼다
MEASURE_TIME = 30      # 측정 시간 (초)
SHORT_TIME = 10        # 앞의 10초만 써도 맞는지 같이 비교한다 (짧게 멈춰서 재도 되는지 보려고)
MIN_BPM = 45           # 이 범위 안에서만 심박수를 찾는다
MAX_BPM = 180
MIN_QUALITY = 0.35     # 신호 품질(0~1)이 이보다 낮으면 "약함"으로 표시한다

# 움직임 기준. 너무 자주 멈추면 값을 키우고, 움직여도 모르면 줄인다 (m을 누르면 지금 값이 보인다)
TURN_LIMIT = 0.30      # 코가 두 눈의 가운데에서 벗어난 정도 (두 눈 사이 거리 = 1)
MOVE_LIMIT = 0.20      # 최근 0.5초 동안 얼굴이 움직인 거리 (두 눈 사이 거리 = 1)
MOVE_TIME = 0.5        # 움직임을 비교하는 시간 (초)
RESTART_TIME = 3       # 이보다 오래 움직이면 처음부터 다시 잰다 (초)

# 피부색 HSV 범위. 피부는 빨강~주황인데, 빨강은 H가 0 근처와 179 근처에 나뉘어 있어서 범위가 두 개다
lower_skin1, upper_skin1 = np.array([0, 25, 50]), np.array([25, 200, 255])
lower_skin2, upper_skin2 = np.array([160, 25, 50]), np.array([179, 200, 255])
MIN_SKIN = 0.3         # 사각형 안에 피부색이 이 비율보다 적으면 그 사진은 마스크 계산에서 뺀다

RATE = 30              # 계산할 때 쓰는 1초당 색 개수

# ===== 준비 1. 몸 찾는 모델 (교안 02-M) =====
base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/pose_landmarker_full.task")
options = vision.PoseLandmarkerOptions(base_options=base_option, num_poses=1)
pose_detector = vision.PoseLandmarker.create_from_options(options)

# 얼굴의 점 번호 (MediaPipe가 정해 둔 것)
NOSE = 0
LEFT_EYE = 2
RIGHT_EYE = 5


# 얼굴 점 3개(코, 왼쪽 눈, 오른쪽 눈)의 픽셀 위치를 구한다. 얼굴이 없으면 None
def find_face(frame):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if len(result.pose_landmarks) == 0:
        return None
    points = result.pose_landmarks[0]
    return np.array([[points[i].x * w, points[i].y * h] for i in (NOSE, LEFT_EYE, RIGHT_EYE)])


# 두 볼의 사각형 (x1, y1, x2, y2) 두 개를 구한다. 잴 수 없으면 빈 리스트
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


# ===== 움직임 확인 =====
face_history = deque()      # 최근 0.5초 동안의 (시각, 얼굴 점 3개). deque는 교안 05-E에서 배웠다


# turn: 얼굴을 옆으로 돌린 정도, move: 최근 0.5초 동안 움직인 정도
def get_motion(face, now):
    nose, left_eye, right_eye = face
    eye_distance = np.linalg.norm(left_eye - right_eye) + 1e-9

    # 정면이면 코가 두 눈의 가운데에 있고, 고개를 돌리면 한쪽 눈으로 가까워진다
    turn = abs(nose[0] - (left_eye[0] + right_eye[0]) / 2) / eye_distance

    face_history.append((now, face))
    while now - face_history[0][0] > MOVE_TIME:
        face_history.popleft()

    # 점 3개의 평균 위치가 가장 멀리 있던 때와 비교한다
    center = face.mean(axis=0)
    move = max(np.linalg.norm(center - old.mean(axis=0)) for _, old in face_history) / eye_distance
    return turn, move


# ===== 피부색만 고르기 (교안 02-E Color Segmentation, 02-F Morphology) =====
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


# 피부는 255, 머리카락이나 안경은 0인 mask를 만든다
def get_skin_mask(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_skin1, upper_skin1) | cv2.inRange(hsv, lower_skin2, upper_skin2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)       # 작은 잡음 제거
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)      # 작은 구멍 메우기


# ===== 심박수 계산 (교안에 없는 부분) =====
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


# 2) 느린 변화를 뺀다. 조명이나 자세가 천천히 변하면 아주 느린 맥박처럼 보이기 때문이다.
#    주변 0.8초의 평균을 빼면, 느린 변화는 지워지고 빠른 맥박은 남는다.
def remove_slow(pulse):
    box = np.ones(int(RATE * 0.8))
    count = np.convolve(np.ones(len(pulse)), box, "same")
    return pulse - np.convolve(pulse, box, "same") / count


# 3) 맥박이 1분에 몇 번 반복되는지 찾는다. (FFT: 신호를 빠르기별로 나누는 계산)
def get_bpm(times, colors):
    # 사진 간격이 조금씩 다르므로, 일정한 간격으로 다시 맞춘다
    even_times = np.arange(times[0], times[-1], 1 / RATE)
    even_colors = np.column_stack([np.interp(even_times, times, colors[:, i]) for i in range(3)])

    # 움직여서 빠진 부분을 표시한다. 시각은 그대로 두기 때문에 이어서 재도 박자가 어긋나지 않는다
    used = np.ones(len(even_times), dtype=bool)
    for i in np.where(np.diff(times) > GAP)[0]:
        used[(even_times > times[i]) & (even_times < times[i + 1])] = False

    pulse = remove_slow(get_pulse(even_colors, used))
    pulse = pulse * np.hanning(len(pulse))              # 양 끝을 부드럽게 줄인다

    size = RATE * 120                                   # 길게 늘려서 0.5 BPM 간격으로 본다
    power = np.abs(np.fft.rfft(pulse, size)) ** 2       # 빠르기별 세기
    bpms = np.fft.rfftfreq(size, 1 / RATE) * 60         # 각 칸이 몇 BPM인지

    in_range = (bpms >= MIN_BPM) & (bpms <= MAX_BPM)
    bpms, power = bpms[in_range], power[in_range]

    # 양옆보다 센 "봉우리" 중에서 가장 센 것이 심박수다.
    # 범위의 맨 끝(45, 180)은 봉우리가 아니라 바깥에서 넘어온 값일 수 있어서 뺀다
    peak = np.zeros(len(power), dtype=bool)
    peak[1:-1] = (power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])
    bpm = bpms[np.argmax(np.where(peak, power, 0))]

    # 품질: 전체 세기 중에서 심박수 근처(앞뒤 5 BPM)에 모인 비율
    quality = power[np.abs(bpms - bpm) <= 5].sum() / (power.sum() + 1e-9)
    return bpm, quality


# ===== 한글 쓰기 =====
# cv2.putText는 한글을 못 써서 PIL로 쓴다. 젯슨에 있는 한글 폰트를 차례로 찾아본다
FONT_FILES = [
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]
font_file = next((path for path in FONT_FILES if os.path.exists(path)), None)
if font_file is None:
    raise SystemExit("한글 폰트가 없습니다. sudo apt install fonts-nanum 을 실행한 뒤 다시 시작하세요.")
small_font = ImageFont.truetype(font_file, 32)
big_font = ImageFont.truetype(font_file, 80)

YELLOW, RED = (255, 255, 0), (255, 0, 0)    # PIL은 색 순서가 R, G, B다


# texts에 있는 글자를 한 번에 쓴다. 글자 하나는 (내용, 위치, 폰트, 색, 기준점)
# 기준점: "la"는 왼쪽 위, "mm"은 한가운데
def draw_texts(frame, texts):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for text, position, font, color, anchor in texts:
        draw.text(position, text, font=font, fill=color, anchor=anchor,
                  stroke_width=2, stroke_fill=(0, 0, 0))    # 검은 테두리를 둘러 잘 보이게
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


# ===== 카메라 (교안 02-J) =====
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
    print("카메라를 열 수 없습니다. sudo systemctl restart nvargus-daemon 후 다시 실행하세요.")

mode = "READY"          # READY(대기) -> MEASURE(측정) -> READY
times, colors = [], []              # 사각형 전체의 평균 색 (마스크 없이)
skin_times, skin_colors = [], []    # 피부색만의 평균 색 (마스크 사용)
show_mask = False
message = "s를 누르면 심박수를 재요"
seen_time = 0           # 마지막으로 얼굴이 보인 시각
still_since = 0         # 마지막으로 가만히 있던 시각

while True:
    ret, frame = cap.read()
    now = time.perf_counter()
    if not ret:
        break

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

    frame = cv2.flip(frame, FLIP_CODE)
    h, w = frame.shape[:2]
    face = find_face(frame)
    boxes = find_cheeks(face, w, h) if face is not None else []

    # ---------- 움직임 확인 ----------
    # warning이 비어 있으면 가만히 정면을 보고 있는 것이다
    warning = ""
    if face is not None:
        seen_time = now
        turn, move = get_motion(face, now)
        if turn > TURN_LIMIT:
            warning = "카메라를 봐 주세요"
        elif move > MOVE_LIMIT:
            warning = "움직이지 마세요"
        elif not boxes:
            warning = "화면 가운데로 가까이 오세요"
    elif now - seen_time > MOVE_TIME:       # 한두 장 놓친 것은 봐준다
        warning = "얼굴이 안 보여요"

    masks = [get_skin_mask(frame[y1:y2, x1:x2]) for x1, y1, x2, y2 in boxes]
    if key == ord("m"):
        show_mask = not show_mask

    # ---------- 대기: s를 누르면 측정 시작 ----------
    if mode == "READY" and key == ord("s"):
        mode, still_since, measured = "MEASURE", now, 0
        times, colors, skin_times, skin_colors = [], [], [], []

    # ---------- 측정: 볼의 평균 색을 모은다 ----------
    elif mode == "MEASURE":
        if warning:
            # 움직임을 알아채기 직전 0.5초도 이미 흔들렸을 수 있으니 지운다
            if now - still_since < MOVE_TIME:
                while times and times[-1] > still_since - MOVE_TIME:
                    times.pop(), colors.pop()
                while skin_times and skin_times[-1] > still_since - MOVE_TIME:
                    skin_times.pop(), skin_colors.pop()
            if now - still_since > RESTART_TIME:    # 오래 움직였으면 처음부터
                times, colors, skin_times, skin_colors = [], [], [], []
        elif boxes:
            still_since = now
            # 많은 픽셀을 평균 내면 작은 색 변화도 보인다. cv2.mean의 결과는 B, G, R 순서다
            rois = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes]
            blue, green, red = np.mean([cv2.mean(roi)[:3] for roi in rois], axis=0)
            colors.append([red, green, blue])
            times.append(now)

            # 두 볼 모두 피부색이 충분할 때만, 피부색 픽셀의 평균도 모은다
            if all(mask.mean() / 255 >= MIN_SKIN for mask in masks):
                blue, green, red = np.mean([cv2.mean(roi, mask)[:3] for roi, mask in zip(rois, masks)], axis=0)
                skin_colors.append([red, green, blue])
                skin_times.append(now)

        measured = get_still_time(np.array(times))[-1] if times else 0
        if measured >= MEASURE_TIME:
            t, c = np.array(times), np.array(colors)
            plain_bpm, _ = get_bpm(t, c)
            if len(skin_times) >= 0.9 * len(times):
                t, c = np.array(skin_times), np.array(skin_colors)
            else:
                print("피부색을 잘 못 찾아서 마스크 없이 계산했습니다. m을 눌러 확인하고 HSV 범위를 조절하세요.")
            bpm, quality = get_bpm(t, c)
            first = get_still_time(t) <= SHORT_TIME     # 앞의 10초만 고른다
            short_bpm, _ = get_bpm(t[first], c[first])
            fps = len(times) / measured
            weak = "" if quality >= MIN_QUALITY else " (신호 약함)"
            print(f"카메라: {MEASURE_TIME}초 {bpm:.0f} BPM, {SHORT_TIME}초 {short_bpm:.0f} BPM, 마스크 없이 {plain_bpm:.0f} BPM, 품질 {quality:.2f}{weak}, FPS {fps:.1f}")

            mode = "READY"
            if quality >= MIN_QUALITY:
                message = f"심박수 {bpm:.0f} BPM   (s: 다시 재기)"
            else:                       # 믿을 수 없는 숫자는 화면에 내지 않고 다시 재게 한다
                message = "신호가 약해요. s를 눌러 다시 재 주세요"

    # ---------- 화면 표시: 색을 다 읽은 뒤에 그린다 ----------
    for (x1, y1, x2, y2), mask in zip(boxes, masks):
        if show_mask:
            frame[y1:y2, x1:x2][mask == 0] = (255, 0, 0)    # 계산에서 빠지는 곳을 파랗게
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255) if warning else (0, 255, 0), 2)

    text = message
    texts = []
    if mode == "MEASURE":
        text = f"재는 중... {max(0, MEASURE_TIME - measured):.0f}초 남음"
        if warning:
            text = "잠깐 멈췄어요" if times else "처음부터 다시 재요. 가만히 있어 주세요"
            texts.append((warning, (w // 2, h - 90), big_font, RED, "mm"))
    texts.append((text, (20, 15), small_font, YELLOW, "la"))
    if show_mask and face is not None:
        texts.append((f"돌림 {turn:.2f}  이동 {move:.2f}", (20, 60), small_font, YELLOW, "la"))
    frame = draw_texts(frame, texts)
    cv2.imshow("Heart Rate Test", frame)

pose_detector.close()
cap.release()
cv2.destroyAllWindows()