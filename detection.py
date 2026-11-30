import cv2
import math
import time
import platform
import os
import csv
import subprocess
import urllib.request
from datetime import datetime
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# --- Config ---
LOG_FILE = "habit_log.csv"
LOG_COOLDOWN_SEC = 2.0
AUDIO_COOLDOWN_SEC = 1.5
TOUCH_THRESHOLD_PX = 25
SUSTAIN_FRAMES = 45  # ~1.5s at 30fps; eating is brief, habits are sustained

FACE_MODEL = "face_landmarker.task"
HAND_MODEL = "hand_landmarker.task"
FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

# Landmark indices (same as 0.10.x; face_landmarker outputs 478 pts)
NOSE_TIP_IDX    = 1
UPPER_LIP_IDX   = 13
LEFT_EYE_IDX    = 468   # left iris center (landmark 468-477 are iris)
RIGHT_EYE_IDX   = 473   # right iris center
INDEX_TIP_IDX   = 8
THUMB_TIP_IDX   = 4

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

# --- Helpers ---
def download_model(url, path):
    if not os.path.exists(path):
        print(f"Downloading {os.path.basename(path)} ...")
        urllib.request.urlretrieve(url, path)
        print(f"  Saved: {path}")

def initialize_csv():
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, mode='w', newline='') as f:
            csv.writer(f).writerow(["Timestamp", "Behavior_Detected"])

def log_habit_event(behavior_label):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, mode='a', newline='') as f:
        csv.writer(f).writerow([timestamp, behavior_label])
    print(f"[LOGGED] {timestamp} - {behavior_label}")

IS_WINDOWS = platform.system() == "Windows"
IS_MAC     = platform.system() == "Darwin"
if IS_WINDOWS:
    import winsound

def play_alarm():
    if IS_WINDOWS:
        winsound.Beep(1000, 250)
    elif IS_MAC:
        subprocess.Popen(['/usr/bin/afplay', '/System/Library/Sounds/Ping.aiff'])
    else:
        print('\a', end='', flush=True)

def dist(p1, p2):
    return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def to_px(landmark, w, h):
    return (int(landmark.x * w), int(landmark.y * h))

def draw_hand(image, hand_lm, w, h):
    pts = [to_px(lm, w, h) for lm in hand_lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(image, pts[a], pts[b], (0, 255, 0), 1)
    for pt in pts:
        cv2.circle(image, pt, 3, (0, 128, 255), -1)

# --- Main ---
def main():
    download_model(FACE_MODEL_URL, FACE_MODEL)
    download_model(HAND_MODEL_URL, HAND_MODEL)
    initialize_csv()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    face_opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.6,
        min_face_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    hand_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    last_audio_time = 0
    last_log_time   = 0
    last_detection_time = None
    session_start = time.time()
    behavior_sustain = {}  # behavior -> consecutive frame count

    with mp_vision.FaceLandmarker.create_from_options(face_opts) as face_det, \
         mp_vision.HandLandmarker.create_from_options(hand_opts) as hand_det:

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Camera feed unavailable.")
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # MediaPipe 1.x uses mp.Image; VIDEO mode needs monotonic ms timestamp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            timestamp_ms = int(time.time() * 1000)

            face_result = face_det.detect_for_video(mp_image, timestamp_ms)
            hand_result = hand_det.detect_for_video(mp_image, timestamp_ms)

            nose_pos = mouth_pos = left_eye_pos = right_eye_pos = None

            # 1. Face landmarks
            if face_result.face_landmarks:
                lm = face_result.face_landmarks[0]
                nose_pos      = to_px(lm[NOSE_TIP_IDX],  w, h)
                mouth_pos     = to_px(lm[UPPER_LIP_IDX], w, h)
                left_eye_pos  = to_px(lm[LEFT_EYE_IDX],  w, h)
                right_eye_pos = to_px(lm[RIGHT_EYE_IDX], w, h)

                for pos, color in [
                    (nose_pos,      (0, 255, 0)),
                    (mouth_pos,     (0, 255, 255)),
                    (left_eye_pos,  (255, 128, 0)),
                    (right_eye_pos, (255, 128, 0)),
                ]:
                    cv2.circle(frame, pos, 4, color, -1)

            # 2. Hand proximity to face targets
            triggered_behaviors = set()
            face_targets = [
                (nose_pos,      "Nose Touch / Mucus",       "NOSE TOUCH"),
                (mouth_pos,     "Nail Biting / Mouth Touch", "NAIL BITING"),
                (left_eye_pos,  "Eye Rubbing",               "EYE RUB"),
                (right_eye_pos, "Eye Rubbing",               "EYE RUB"),
            ]

            if hand_result.hand_landmarks:
                for hand_lm in hand_result.hand_landmarks:
                    draw_hand(frame, hand_lm, w, h)

                    index_pos = to_px(hand_lm[INDEX_TIP_IDX], w, h)
                    thumb_pos = to_px(hand_lm[THUMB_TIP_IDX], w, h)

                    for finger_pos in [index_pos, thumb_pos]:
                        for target_pos, behavior, _ in face_targets:
                            if target_pos and dist(finger_pos, target_pos) < TOUCH_THRESHOLD_PX:
                                triggered_behaviors.add(behavior)
                                cv2.line(frame, finger_pos, target_pos, (0, 0, 255), 3)

            # 3. Sustain debounce — ignore brief contacts (eating, gesturing)
            for b in list(behavior_sustain):
                if b not in triggered_behaviors:
                    del behavior_sustain[b]
            for b in triggered_behaviors:
                behavior_sustain[b] = behavior_sustain.get(b, 0) + 1

            sustained_behaviors = {b for b, n in behavior_sustain.items() if n >= SUSTAIN_FRAMES}

            # Pending indicator: hand near face but not yet sustained
            if triggered_behaviors and not sustained_behaviors:
                cv2.putText(frame, "...", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2, cv2.LINE_AA)

            current_time = time.time()
            alert_triggered = bool(sustained_behaviors)

            if alert_triggered:
                last_detection_time = current_time
                alert_msg = " | ".join(
                    "NOSE TOUCH" if "Nose" in b else
                    "NAIL BITING" if "Nail" in b else "EYE RUB"
                    for b in sustained_behaviors
                )
                cv2.rectangle(frame, (0, 0), (w-1, h-1), (0, 0, 255), 12)
                cv2.rectangle(frame, (0, 0), (w-1, 60), (0, 0, 255), -1)
                cv2.putText(frame, f"ALERT: {alert_msg}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

                if current_time - last_audio_time > AUDIO_COOLDOWN_SEC:
                    play_alarm()
                    last_audio_time = current_time

                if current_time - last_log_time > LOG_COOLDOWN_SEC:
                    log_habit_event(", ".join(sorted(sustained_behaviors)))
                    last_log_time = current_time

            # 4. Streak display
            streak_sec = int(current_time - last_detection_time) if last_detection_time else int(current_time - session_start)
            streak_label = f"Clean: {streak_sec}s" if not alert_triggered else "Clean: 0s"
            streak_color = (0, 200, 80) if streak_sec >= 10 and not alert_triggered else (200, 200, 200)
            cv2.putText(frame, streak_label, (w-160, h-15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, streak_color, 2, cv2.LINE_AA)

            cv2.imshow("HRT Computer Vision Tracker", frame)
            if cv2.waitKey(5) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
