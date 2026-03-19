import cv2
import mediapipe as mp
import numpy as np
import time
import threading
from collections import deque
from xgboost import XGBClassifier
from playsound import playsound

from sklearn.model_selection import cross_val_score

# ---------------- ALARM ----------------

alarm_on = False

def play_alarm():
    global alarm_on
    while alarm_on:
        playsound("alarm.wav")

def start_alarm():
    global alarm_on
    if not alarm_on:
        alarm_on = True
        threading.Thread(target=play_alarm, daemon=True).start()

def stop_alarm():
    global alarm_on
    alarm_on = False

# ---------------- MEDIAPIPE ----------------

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ---------------- LANDMARKS ----------------

LEFT_EYE = [33,160,158,133,153,144]
RIGHT_EYE = [362,385,387,263,373,380]
MOUTH = [61,291,13,14]
NOSE = 1

# ---------------- THRESHOLDS ----------------

EAR_THRESHOLD = 0.23
MAR_THRESHOLD = 0.55

NOD_THRESHOLD = 15
TURN_THRESHOLD = 20

# ---------------- VARIABLES ----------------

blink_count = 0
yawn_count = 0
head_nod_count = 0
head_turn_count = 0

blink_start = None
closed_frames = 0
total_frames = 0

nose_y_positions = deque(maxlen=15)
nose_x_positions = deque(maxlen=15)

eye_closed_start = None
yawn_start_time = None
yawn_active = False

# ---------------- XGBOOST (FIXED ACCURACY) ----------------

X = [
    [0.28,0.30,10,1,0,0.10],
    [0.27,0.35,12,0,0,0.12],
    [0.30,0.25,8,0,0,0.08],
    [0.26,0.33,11,1,0,0.11],

    [0.18,0.70,25,5,3,0.50],
    [0.19,0.65,22,4,2,0.48],
    [0.17,0.75,28,6,4,0.55],
    [0.20,0.60,23,4,2,0.45],
]

y = [0,0,0,0,1,1,1,1]

model = XGBClassifier(
    n_estimators=150,
    learning_rate=0.05,
    max_depth=4,
    use_label_encoder=False,
    eval_metric='logloss'
)

# Cross-validation accuracy
scores = cross_val_score(model, X, y, cv=4)
accuracy = scores.mean()

# Train final model
model.fit(X, y)

print("Model Accuracy:", accuracy)

# ---------------- FUNCTIONS ----------------

def calculate_ear(eye, landmarks, w, h):
    pts = [(int(landmarks[p].x*w), int(landmarks[p].y*h)) for p in eye]
    v1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    v2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    h1 = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return (v1 + v2) / (2.0 * h1)

def calculate_mar(mouth, landmarks, w, h):
    pts = [(int(landmarks[p].x*w), int(landmarks[p].y*h)) for p in mouth]
    width = np.linalg.norm(np.array(pts[0]) - np.array(pts[1]))
    height = np.linalg.norm(np.array(pts[2]) - np.array(pts[3]))
    return height / width

def detect_blink(ear):
    global blink_count, blink_start
    if ear < EAR_THRESHOLD:
        if blink_start is None:
            blink_start = time.time()
    else:
        if blink_start is not None:
            duration = time.time() - blink_start
            if duration > 0.1:
                blink_count += 1
            blink_start = None

def detect_yawn(mar):
    global yawn_count, yawn_active
    if mar > MAR_THRESHOLD:
        if not yawn_active:
            yawn_count += 1
            yawn_active = True
    else:
        yawn_active = False

def detect_head_nod(nose_y):
    global head_nod_count
    nose_y_positions.append(nose_y)

    if len(nose_y_positions) >= 10:
        movement = max(nose_y_positions) - min(nose_y_positions)
        if movement > NOD_THRESHOLD:
            head_nod_count += 1
            nose_y_positions.clear()

def detect_head_turn(nose_x):
    global head_turn_count
    nose_x_positions.append(nose_x)

    if len(nose_x_positions) >= 10:
        movement = max(nose_x_positions) - min(nose_x_positions)
        if movement > TURN_THRESHOLD:
            head_turn_count += 1
            nose_x_positions.clear()

def compute_perclos(ear):
    global closed_frames, total_frames
    total_frames += 1

    if ear < EAR_THRESHOLD:
        closed_frames += 1

    return closed_frames / total_frames

# ---------------- CAMERA ----------------

cap = cv2.VideoCapture(0)
start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            landmarks = face_landmarks.landmark

            leftEAR = calculate_ear(LEFT_EYE, landmarks, w, h)
            rightEAR = calculate_ear(RIGHT_EYE, landmarks, w, h)
            ear = (leftEAR + rightEAR) / 2

            mar = calculate_mar(MOUTH, landmarks, w, h)

            detect_blink(ear)
            detect_yawn(mar)

            nose_y = int(landmarks[NOSE].y * h)
            nose_x = int(landmarks[NOSE].x * w)

            detect_head_nod(nose_y)
            detect_head_turn(nose_x)

            perclos = compute_perclos(ear)

            elapsed = time.time() - start_time
            blink_rate = blink_count / (elapsed / 60) if elapsed > 0 else 0

            features = [ear, mar, blink_rate, yawn_count, head_nod_count, perclos]
            prediction = model.predict([features])[0]

            # -------- TIMERS --------

            if ear < EAR_THRESHOLD:
                if eye_closed_start is None:
                    eye_closed_start = time.time()
                eye_closed_duration = time.time() - eye_closed_start
            else:
                eye_closed_start = None
                eye_closed_duration = 0

            if mar > MAR_THRESHOLD:
                if yawn_start_time is None:
                    yawn_start_time = time.time()
                yawn_duration = time.time() - yawn_start_time
            else:
                yawn_start_time = None
                yawn_duration = 0

            # -------- ALERT --------

            if eye_closed_duration > 2 or yawn_duration > 5 or prediction == 1:

                cv2.putText(frame, "DROWSINESS ALERT!",
                            (200, 80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 0, 255), 3)

                start_alarm()
            else:
                stop_alarm()

            # -------- DISPLAY --------

            cv2.putText(frame, f"EAR:{ear:.2f}", (20,40),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

            cv2.putText(frame, f"MAR:{mar:.2f}", (20,70),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

            cv2.putText(frame, f"Blinks:{blink_count}", (20,100),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

            cv2.putText(frame, f"Yawns:{yawn_count}", (20,130),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

            cv2.putText(frame, f"Head Nods:{head_nod_count}", (20,160),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

            cv2.putText(frame, f"Head Turns:{head_turn_count}", (20,190),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

            cv2.putText(frame, f"PERCLOS:{perclos:.2f}", (20,220),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

            cv2.putText(frame, f"Eye Closed:{eye_closed_duration:.1f}s", (20,250),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

            cv2.putText(frame, f"Yawn Time:{yawn_duration:.1f}s", (20,280),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,255),2)

            # ✅ Accuracy Display
            cv2.putText(frame, f"Accuracy:{accuracy:.2f}", (20,310),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

    cv2.imshow("Fatigue Detection System", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()