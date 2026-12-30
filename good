# Claude(AI)가 만든 예제입니다. 수업 코드를 바탕으로 작성했습니다.
#
# 얼굴 영상으로 심박수 재기 (정확도 테스트)
#   심장이 뛸 때마다 얼굴의 피가 늘었다 줄면서, 피부색이 눈에 안 보일 만큼 조금씩 변한다.
#   볼의 평균 색을 30초 동안 모아서, 색이 1분에 몇 번 변했는지 센다.
#
# 흐름: 사진 받기 -> 볼 찾기 -> 피부색만 고르기 -> 평균 색 저장 (30초 반복) -> 심박수 계산 -> 스마트워치 값과 비교
#
# 앉아도 되고 서도 된다. 재는 동안에만 멈춰서 카메라를 본다.
#
# 조작: s = 측정 시작 / 숫자 입력 후 Enter = 워치 값 저장 / q = 종료하고 결과 보기
#       m = 피부색 마스크 보기 (파랗게 칠해진 곳이 계산에서 빠지는 곳)
#
# 교안에 있는 것: 카메라 열기(02-J), MediaPipe Pose(02-M), ROI와 평균(01, 02),
#               HSV 피부색 마스크(02-B, 02-E), Morphology(02-F), FPS(04-F)
# 교안에 없는 것: "심박수 계산" 함수 2개 (get_pulse, get_bpm)
#
# 주의: 의료용이 아니라 참고용이다.

import csv
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ===== 직접 조절하는 값 =====
FLIP_CODE = 0          # 수업 코드와 같은 값. 화면이 거꾸로 보이면 1로 바꾼다
MEASURE_TIME = 30      # 측정 시간 (초)
SHORT_TIME = 10        # 앞의 10초만 써도 맞는지 같이 비교한다 (짧게 멈춰서 재도 되는지 보려고)
MIN_BPM = 45           # 이 범위 안에서만 심박수를 찾는다
MAX_BPM = 180
MIN_QUALITY = 0.35     # 신호 품질(0~1)이 이보다 낮으면 "약함"으로 표시한다

# 피부색 HSV 범위. 피부는 빨강~주황인데, 빨강은 H가 0 근처와 179 근처에 나뉘어 있어서 범위가 두 개다
lower_skin1, upper_skin1 = np.array([0, 25, 50]), np.array([25, 200, 255])
lower_skin2, upper_skin2 = np.array([160, 25, 50]), np.array([179, 200, 255])
MIN_SKIN = 0.3         # 사각형 안에 피부색이 이 비율보다 적으면 그 사진은 마스크 계산에서 뺀다

RATE = 30              # 계산할 때 쓰는 1초당 색 개수
RESULT_FILE = "heart_result.csv"

# ===== 준비 1. 몸 찾는 모델 (교안 02-M) =====
base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/pose_landmarker_full.task")
options = vision.PoseLandmarkerOptions(base_options=base_option, num_poses=1)
pose_detector = vision.PoseLandmarker.create_from_options(options)

# 얼굴의 점 번호 (MediaPipe가 정해 둔 것)
NOSE = 0
LEFT_EYE = 2
RIGHT_EYE = 5


# 두 볼의 사각형 (x1, y1, x2, y2) 두 개를 구한다. 얼굴이 없으면 빈 리스트
def find_cheeks(frame):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if len(result.pose_landmarks) == 0:
        return []

    points = result.pose_landmarks[0]
    nose_y = points[NOSE].y * h
    eye_distance = abs(points[LEFT_EYE].x - points[RIGHT_EYE].x) * w
    size = int(eye_distance * 0.22)     # 얼굴이 가까울수록 사각형도 커진다
    if size < 5:
        return []                       # 얼굴이 너무 멀거나 옆을 보고 있음

    boxes = []
    for eye in (LEFT_EYE, RIGHT_EYE):
        x = int(points[eye].x * w)      # 볼의 가로 위치 = 눈의 가로 위치
        y = int(nose_y)                 # 볼의 세로 위치 = 코끝 높이
        if x - size < 0 or y - size < 0 or x + size > w or y + size > h:
            return []                   # 볼이 화면 밖으로 나감
        boxes.append((x - size, y - size, x + size, y + size))
    return boxes


# ===== 피부색만 고르기 (교안 02-E Color Segmentation, 02-F Morphology) =====
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


# 피부는 255, 머리카락이나 안경은 0인 mask를 만든다
def get_skin_mask(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_skin1, upper_skin1) | cv2.inRange(hsv, lower_skin2, upper_skin2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)       # 작은 잡음 제거
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)      # 작은 구멍 메우기


# ===== 심박수 계산 (교안에 없는 부분) =====
# 1) 색 변화에서 맥박만 골라낸다. POS라는 공개된 방법이다. (Wang 외, 2017)
#    조명이 변하면 R, G, B가 같이 변하지만, 피가 늘고 줄 때는 G가 가장 크게 변한다.
#    그래서 R, G, B를 서로 빼 주면 조명 변화는 지워지고 맥박이 남는다.
def get_pulse(colors):
    size = int(RATE * 1.6)              # 1.6초씩 잘라서 계산한다
    pulse = np.zeros(len(colors))
    for i in range(len(colors) - size + 1):
        part = colors[i:i + size]
        part = part / part.mean(axis=0)                 # 평균을 1로 맞춘다
        r, g, b = part[:, 0], part[:, 1], part[:, 2]
        x = g - b
        y = g + b - 2 * r
        p = x + y * x.std() / (y.std() + 1e-9)
        pulse[i:i + size] += p - p.mean()
    return pulse


# 2) 맥박이 1분에 몇 번 반복되는지 찾는다. (FFT: 신호를 빠르기별로 나누는 계산)
def get_bpm(times, colors):
    # 사진 간격이 조금씩 다르므로, 일정한 간격으로 다시 맞춘다
    even_times = np.arange(times[0], times[-1], 1 / RATE)
    even_colors = np.column_stack([np.interp(even_times, times, colors[:, i]) for i in range(3)])

    pulse = get_pulse(even_colors)
    pulse = pulse * np.hanning(len(pulse))              # 양 끝을 부드럽게 줄인다

    size = RATE * 120                                   # 길게 늘려서 0.5 BPM 간격으로 본다
    power = np.abs(np.fft.rfft(pulse, size)) ** 2       # 빠르기별 세기
    bpms = np.fft.rfftfreq(size, 1 / RATE) * 60         # 각 칸이 몇 BPM인지

    in_range = (bpms >= MIN_BPM) & (bpms <= MAX_BPM)
    bpms, power = bpms[in_range], power[in_range]
    bpm = bpms[np.argmax(power)]                        # 가장 센 빠르기 = 심박수

    # 품질: 전체 세기 중에서 심박수 근처(앞뒤 5 BPM)에 모인 비율
    quality = power[np.abs(bpms - bpm) <= 5].sum() / (power.sum() + 1e-9)
    return bpm, quality


# ===== 결과 정리 =====
def print_summary(results):
    if len(results) == 0:
        print("저장한 측정이 없습니다.")
        return

    print("\n번호  30초  10초  마스크없이  워치  품질")
    for i, (camera, short, plain, watch, quality) in enumerate(results):
        print(f"{i + 1:3d}  {camera:5.0f} {short:5.0f} {plain:9.0f} {watch:7d}   {quality:.2f}")

    errors = [abs(camera - watch) for camera, short, plain, watch, quality in results]
    short_errors = [abs(short - watch) for camera, short, plain, watch, quality in results]
    plain_errors = [abs(plain - watch) for camera, short, plain, watch, quality in results]
    watches = [watch for camera, short, plain, watch, quality in results]
    print()
    for name, values in (("30초", errors), ("10초", short_errors), ("마스크 없이 30초", plain_errors)):
        good = sum(error <= 10 for error in values)
        print(f"{name}: 평균 차이 {np.mean(values):.1f} BPM, 차이 10 이하 {len(values)}번 중 {good}번")

    if len(results) < 5:
        print("아직 5번이 안 됐습니다. 더 재 보세요.")
    if max(watches) - min(watches) < 15:
        print("심박수가 거의 비슷할 때만 쟀습니다. 가볍게 움직인 뒤에도 재 봐야 믿을 수 있습니다.")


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

mode = "READY"          # READY(대기) -> MEASURE(측정) -> INPUT(워치 값 입력) -> READY
times, colors = [], []              # 사각형 전체의 평균 색 (마스크 없이)
skin_times, skin_colors = [], []    # 피부색만의 평균 색 (마스크 사용)
show_mask = False
typed = ""              # 입력 중인 워치 값
message = "Press s to start"
results = []            # (30초 값, 10초 값, 마스크 없이 잰 값, 워치 값, 품질)

while True:
    ret, frame = cap.read()
    now = time.perf_counter()
    if not ret:
        break

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

    frame = cv2.flip(frame, FLIP_CODE)
    boxes = find_cheeks(frame)
    masks = [get_skin_mask(frame[y1:y2, x1:x2]) for x1, y1, x2, y2 in boxes]
    if key == ord("m"):
        show_mask = not show_mask

    # ---------- 대기: s를 누르면 측정 시작 ----------
    if mode == "READY" and key == ord("s"):
        if boxes:
            mode = "MEASURE"
            times, colors, skin_times, skin_colors = [], [], [], []
        else:
            message = "No face. Look at the camera"

    # ---------- 측정: 볼의 평균 색을 모은다 ----------
    elif mode == "MEASURE":
        if boxes:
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
        lost = now - times[-1] if times else 0

        if lost > 1:
            mode, message = "READY", "Face lost. Press s to retry"
        elif times and now - times[0] >= MEASURE_TIME:
            t, c = np.array(times), np.array(colors)
            plain_bpm, _ = get_bpm(t, c)
            if len(skin_times) >= 0.9 * len(times):
                t, c = np.array(skin_times), np.array(skin_colors)
            else:
                print("피부색을 잘 못 찾아서 마스크 없이 계산했습니다. m을 눌러 확인하고 HSV 범위를 조절하세요.")
            bpm, quality = get_bpm(t, c)
            first = t - t[0] <= SHORT_TIME              # 앞의 10초만 고른다
            short_bpm, _ = get_bpm(t[first], c[first])
            fps = len(times) / (times[-1] - times[0])
            weak = "" if quality >= MIN_QUALITY else " (weak signal)"
            print(f"카메라: 30초 {bpm:.0f} BPM, 10초 {short_bpm:.0f} BPM, 마스크 없이 {plain_bpm:.0f} BPM, 품질 {quality:.2f}{weak}, FPS {fps:.1f}")
            mode, typed = "INPUT", ""
            message = f"Camera: {bpm:.0f} BPM{weak}"

    # ---------- 입력: 워치 값을 받아서 파일에 저장 ----------
    elif mode == "INPUT":
        if ord("0") <= key <= ord("9") and len(typed) < 3:
            typed += chr(key)
        elif key in (8, 127):           # Backspace
            typed = typed[:-1]
        elif key in (10, 13) and typed:  # Enter
            results.append((bpm, short_bpm, plain_bpm, int(typed), quality))
            with open(RESULT_FILE, "a", newline="") as f:
                csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"),
                                        round(bpm, 1), round(short_bpm, 1), round(plain_bpm, 1), int(typed), round(quality, 2), round(fps, 1)])
            message = f"Saved {len(results)}. Camera {bpm:.0f} / Watch {typed}. Press s"
            mode = "READY"

    # ---------- 화면 표시: 색을 다 읽은 뒤에 그린다 ----------
    for (x1, y1, x2, y2), mask in zip(boxes, masks):
        if show_mask:
            frame[y1:y2, x1:x2][mask == 0] = (255, 0, 0)    # 계산에서 빠지는 곳을 파랗게
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    text = message
    if mode == "MEASURE":
        passed = now - times[0] if times else 0
        text = f"Measuring... {max(0, MEASURE_TIME - passed):.0f}s  Do not move"
    elif mode == "INPUT":
        text = message + f"  Watch: {typed}_ (Enter)"
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.imshow("Heart Rate Test", frame)

pose_detector.close()
cap.release()
cv2.destroyAllWindows()
print_summary(results)
