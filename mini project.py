import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_option = python.BaseOptions(model_asset_path="src/models/MediaPipe/hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=base_option, num_hands=2)
hand_detector = vision.HandLandmarker.create_from_options(options)

THUMB_TIP = 4   # 
INDEX_TIP = 8   # 

signal_fingers = [
    (9, 10, 11),   # 
    (13, 14, 15),  # 
    (17, 18, 19),  # 
]

lower_green = np.array([30, 60, 90], dtype=np.uint8)
upper_green = np.array([230, 115, 180], dtype=np.uint8)


GRAB_RATIO = 1.5    # radius range
OPEN_ANGLE = 150    #  open-> ???? angle
NEED_FINGERS = 3    # stop condition finger
HOLD_TIME = 1.0     # stop condition finger
MISS_TIME = 0.3     # 

start_time = None   # 
last_time = 0       # 
stop = False        # 


def get_angle(a, b, c):
    v1 = np.array([a.x - b.x, a.y - b.y, a.z - b.z])  
    v2 = np.array([c.x - b.x, c.y - b.y, c.z - b.z])  
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)) 
    cos = np.clip(cos, -1, 1)          
    return np.degrees(np.arccos(cos))  


#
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
   
    ret, frame = cap.read()
    if not ret:     
        break
    frame = cv2.flip(frame, 0)  
    h, w = frame.shape[:2]      


    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hand_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    mask = cv2.inRange(lab, lower_green, upper_green)      

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=4) 

  
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

   
    ball_found = False
    if len(contours) > 0:
        ball = max(contours, key=cv2.contourArea)          
        if cv2.contourArea(ball) > 500:                    
            ball_found = True
            (x, y), radius = cv2.minEnclosingCircle(ball)  

    holding = False    
    signal = False    
    if ball_found:
        for hand in result.hand_landmarks:
           
            thumb = hand[THUMB_TIP]
            index = hand[INDEX_TIP]
            thumb_dist = np.hypot(thumb.x * w - x, thumb.y * h - y)  
            index_dist = np.hypot(index.x * w - x, index.y * h - y) 

            if thumb_dist < radius * GRAB_RATIO and index_dist < radius * GRAB_RATIO:
                holding = True

                count = 0
                for a, b, c in signal_fingers:
                    if get_angle(hand[a], hand[b], hand[c]) >= OPEN_ANGLE:
                        count += 1
                if count >= NEED_FINGERS:
                    signal = True

    # maintain 1
    now = time.time()
    if signal:
        if start_time is None:            
            start_time = now
        last_time = now
        if now - start_time >= HOLD_TIME:  
            stop = True
    elif now - last_time > MISS_TIME:      
        start_time = None

    # draw
    for hand in result.hand_landmarks:

        for p in hand:
            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 5, (50, 50, 255), -1)
    if ball_found:
        cv2.circle(frame, (int(x), int(y)), int(radius+25), (255, 0, 0), 3)

    # BGR
    if stop:
        text, color = "STOP", (0, 0, 255)       # red
    elif holding:
        text, color = "READY", (0, 255, 255)    # yellow
    else:
        text, color = "WAIT", (0, 255, 0)       # green

    if stop:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 30)  #red nemo
        cv2.putText(frame, "DANGER r to reset", (40, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    cv2.putText(frame, text, (40, 110), cv2.FONT_HERSHEY_SIMPLEX, 3, color, 8)

    # 
    cv2.imshow("Factory STOP Signal", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):    # q: simai
        break
    if key == ord("r"):    # r: STOP no
        stop = False
        start_time = None

hand_detector.close()
cap.release()
cv2.destroyAllWindows()